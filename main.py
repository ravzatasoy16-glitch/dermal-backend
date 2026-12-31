import os
import io
import gc
import time
import base64
import asyncio
import traceback
import urllib.request
from datetime import datetime
from zoneinfo import ZoneInfo
from typing import Optional
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from google import genai
from supabase import create_client, Client

# --- KESİN VE KALICI .ENV ÇÖZÜMÜ ---
from dotenv import load_dotenv
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- GEMINI İSTEMCİSİ ---
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=GEMINI_API_KEY)

# --- SUPABASE BAĞLANTISI ---
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")
supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)

ISTANBUL_TZ = ZoneInfo("Europe/Istanbul")

# --- SINIF SIRASI ---
HASTALIK_ISIMLERI = [
    "acne", "benign_nv", "diger", "eczema", "melanoma", "psoriasis", "tinea"
]

MODEL_PATH = os.path.join(BASE_DIR, "models", "best_resnet50_stage2.pth")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_model():
    if not os.path.exists(MODEL_PATH):
        raise RuntimeError(f"KRİTİK HATA: Model dosyası bulunamadı -> {MODEL_PATH}")

    ckpt = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
    classes = ckpt["classes"] if isinstance(ckpt, dict) and "classes" in ckpt else HASTALIK_ISIMLERI

    model = models.resnet50(weights=None)
    model.fc = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(model.fc.in_features, len(classes)),
    )

    state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()
    print("ResNet50 Stage2 Modeli başarıyla yüklendi ve cihazda aktif:", DEVICE, flush=True)
    return model, classes

model, AKTIF_SINIFLAR = load_model()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# --- 3 FOTOĞRAF ZORUNLU ---
class DegerlendirmeRequest(BaseModel):
    tc_no: str
    sikayet_detayi: str
    bolge: str
    sure: str
    aile_oykusu: str
    tarih: Optional[str] = None
    foto1_base64: str
    foto2_base64: str
    foto3_base64: str

# ========================================================
# SUNUCUYU UYANIK TUTAN PING SİSTEMİ
# ========================================================
@app.get("/ping")
def ping_server():
    return {"status": "alive", "message": "Sunucu uyanık!"}

@app.on_event("startup")
async def startup_event():
    async def keep_awake():
        while True:
            await asyncio.sleep(600)
            try:
                url = os.getenv("RENDER_URL")
                if url:
                    urllib.request.urlopen(url)
                    print(f"[PING] Sunucu uyanık tutuldu! ({datetime.now(ISTANBUL_TZ).isoformat()})", flush=True)
                else:
                    print("[PING UYARI] RENDER_URL bulunamadı, ping atılamıyor.", flush=True)
            except Exception as e:
                print(f"[PING HATA] {str(e)}", flush=True)

    asyncio.create_task(keep_awake())

# ========================================================
# YARDIMCI FONKSİYONLAR
# ========================================================
def decode_b64(b64_str: str) -> Optional[bytes]:
    if not b64_str:
        return None
    b64_str = b64_str.strip()
    if "," in b64_str:
        b64_str = b64_str.split(",", 1)[1]
    b64_str = "".join(b64_str.split())
    b64_str += "=" * ((4 - len(b64_str) % 4) % 4)
    return base64.b64decode(b64_str)

def kucult_pil_gorsel(pil_img: Image.Image, max_boyut: int = 800, kalite: int = 75) -> Image.Image:
    """Gemini için bellek dostu küçültülmüş ve JPEG sıkıştırılmış görsel döner."""
    kopya = pil_img.copy()
    kopya.thumbnail((max_boyut, max_boyut))
    buf = io.BytesIO()
    kopya.save(buf, format="JPEG", quality=kalite, optimize=True)
    kopya.close()
    del kopya
    buf.seek(0)
    kucuk_img = Image.open(buf).convert("RGB")
    kucuk_img.load()
    buf.close()
    del buf
    return kucuk_img

# ========================================================
# ARKA PLANDA ÇALIŞACAK ANALİZ FONKSİYONU (512 MB RAM DOSTU)
# ========================================================
def arka_planda_analiz_yap(req: DegerlendirmeRequest, kayit_id: int):
    gemini_gorselleri = []
    toplam_probs = None
    basarili_foto_sayisi = 0

    try:
        timestamp = int(time.time())
        foto_b64_list = [req.foto1_base64, req.foto2_base64, req.foto3_base64]
        foto_urls = [None, None, None]

        # 1) HER FOTOĞRAFI TEK TEK İŞLE: DECODE -> STORAGE -> RESNET50 -> KÜÇÜLT -> TEMİZLE
        for i, b64_str in enumerate(foto_b64_list, start=1):
            img_bytes = decode_b64(b64_str)
            if not img_bytes:
                raise ValueError(f"{i}. fotoğraf base64 verisi çözülemedi.")

            # Storage yüklemesi
            try:
                path = f"{req.tc_no}_{timestamp}_f{i}.jpg"
                supabase.storage.from_("fotograflar").upload(path, img_bytes, {"content-type": "image/jpeg"})
                foto_urls[i - 1] = supabase.storage.from_("fotograflar").get_public_url(path)
            except Exception as e:
                print(f"Foto{i} Storage Yükleme Hatası:", e, flush=True)

            # ResNet50 analizi ve Gemini için küçültme
            with Image.open(io.BytesIO(img_bytes)) as img:
                rgb_img = img.convert("RGB")

                # Tensor & tahmin
                input_tensor = transform(rgb_img).unsqueeze(0).to(DEVICE)
                with torch.no_grad():
                    outputs = model(input_tensor)
                    probs = torch.nn.functional.softmax(outputs[0].float(), dim=0).cpu()

                if toplam_probs is None:
                    toplam_probs = probs
                else:
                    toplam_probs = toplam_probs + probs
                basarili_foto_sayisi += 1

                # Gemini için küçültülmüş kopya
                gemini_gorselleri.append(kucult_pil_gorsel(rgb_img, max_boyut=800, kalite=75))

                # Ara nesneleri hemen temizle
                rgb_img.close()
                del rgb_img, input_tensor, outputs, probs

            del img_bytes
            gc.collect()

        # Storage linklerini DB'ye yaz (Restart koruması)
        supabase.table("analizler").update({
            "foto1": foto_urls[0],
            "foto2": foto_urls[1],
            "foto3": foto_urls[2],
        }).eq("id", kayit_id).execute()

        # 2) 3 FOTOĞRAFIN ORTALAMA OLASILIK HESABI
        ortalama_probs = toplam_probs / basarili_foto_sayisi
        top_prob, top_catid = torch.topk(ortalama_probs, 3)

        turkce_isimler = {
            "acne": "Akne (Sivilce)",
            "benign_nv": "İyi Huylu Ben",
            "diger": "Bilinmeyen/Diğer",
            "eczema": "Egzama",
            "melanoma": "Melanom",
            "psoriasis": "Sedef Hastalığı",
            "tinea": "Mantar Enfeksiyonu"
        }

        top_3_listesi = []
        for i in range(3):
            idx = top_catid[i].item()
            conf = round(top_prob[i].item() * 100, 2)
            name = AKTIF_SINIFLAR[idx]
            gercek_isim = turkce_isimler.get(name, name)
            top_3_listesi.append(f"{gercek_isim} (Ortalama Güven Skoru: %{conf})")

        yan_yana_tahminler = ", ".join(top_3_listesi)
        en_yuksek_idx = top_catid[0].item()
        en_yuksek_sinif_adi = AKTIF_SINIFLAR[en_yuksek_idx]

        del toplam_probs, ortalama_probs
        gc.collect()

        # 3) GEMINI / KURAL TABANLI HEKİM RAPORU
        if en_yuksek_sinif_adi == "diger":
            ai_raporu = (
                "Gönderilen üç görselin ortalama analiz sonucu ana hastalık sınıflarıyla eşleşmemiş ve diğer kategorisine girmiştir. "
                "Bu nedenle otomatik ön değerlendirme raporu üretilememiştir; görsellerin ve hasta şikayetlerinin doğrudan hekim tarafından değerlendirilmesi uygundur."
            )
        elif en_yuksek_sinif_adi == "melanoma":
            ai_raporu = (
                "Üç görselin ortalama ön analiz bulguları melanom riski işaret etmektedir. "
                "Teledermatolojik ön değerlendirme tek başına yeterli olmayıp, hastanın yüz yüze dermatoskopik muayeneye çağrılması ve ileri tetkik planlanması hekim takdirindedir."
            )
        else:
            prompt = f"""
Sen bir dermatoloji klinik karar destek sistemi için hekime yönelik ön rapor hazırlayan bir asistansın.
Bu metin hastaya gitmez; doğrudan muayene öncesinde doktora yol göstermek için hazırlanır.

HASTA BİLGİLERİ:
- Şikayet Bölgesi: "{req.bolge}"
- Şikayet Süresi: "{req.sure}"
- Şikayet Detayı: "{req.sikayet_detayi}"
- Aile Öyküsü: "{req.aile_oykusu}"

3 FOTOĞRAFLIK ORTALAMA ÖN ANALİZ TAHMİN ORANLARI:
{yan_yana_tahminler}

KATI YAZIM KURALLARI:
1. HİÇBİR ŞEKİLDE markdown formatı KULLANMA (#, **, -, * vb. yasak). Sadece düz paragraflar yaz.
2. Hastaya doğrudan hitap etme ("durumunuz", "kaçınmalısınız", "kaşımamalısınız" gibi ifadeler kullanma). Metin hekime hitaben nesnel olsun.
3. Ağır tıbbi/Latince terimlere boğma; hekimin kolayca okuyabileceği sade ve anlaşılır bir Türkçe kullan.
4. Paragraf sayısını 3 ile sınırlama; konunun akışına göre en az 3, en fazla 6 düz paragraf yaz (gerektiğinde 3-4 paragrafta da tamamlayabilirsin).
5. Yüzdelik oranları yazıyla yazma; daima "%72.5" gibi rakam ve % sembolüyle belirt.
6. İlk paragrafta hastanın şikayetini, süresini, aile öyküsünü, üç görselin genel görünümünü ve öne çıkan olasılıkları özetle.
7. Aradaki paragraflarda hekimin görüşmede hastaya önerebileceği günlük bakım notlarını, dikkat edilmesi gereken etkenleri ve ek sorgulanabilecek noktaları pratik öneri diliyle aktar.
8. Son paragrafta şu çerçeveyi koru: "Bu rapor bir yapay zeka klinik karar destek sistemi tarafından üretilmiş ön değerlendirme metni olup kesin tanı niteliği taşımamaktadır; nihai tanı ve tedavi planı uzman hekim muayenesi sonucunda netleşecektir."
            """

            ai_raporu = ""
            basarili_oldu = False
            denenecek_modeller = ['gemini-3.8-flash', 'gemini-3.5-flash-lite', 'gemini-3.1-pro-preview']

            for model_adi in denenecek_modeller:
                if basarili_oldu:
                    break
                print(f"\n[SİSTEM] {model_adi} modeline bağlanılıyor (3 görsel)...", flush=True)

                for deneme in range(3):
                    try:
                        response = client.models.generate_content(
                            model=model_adi,
                            contents=[prompt, *gemini_gorselleri]
                        )
                        ai_raporu = response.text.strip()
                        basarili_oldu = True
                        print(f"[BAŞARILI] Rapor {model_adi} modelinden alındı!", flush=True)
                        break

                    except Exception as e:
                        print(f"[HATA] {model_adi} (Deneme {deneme+1}/3) başarısız oldu. Sebep: {str(e)}", flush=True)
                        if deneme < 2:
                            time.sleep((deneme + 1) * 2)
                        else:
                            print(f"[UYARI] {model_adi} tıkandı! Yedek modele geçiliyor...", flush=True)

            if not basarili_oldu or not ai_raporu:
                ai_raporu = "Yapay zeka ön raporu şu an üretilemedi; hastanın şikayetleri ve görselleri inceleme ekranında yer almaktadır."

        # 4) RAPORU VERİTABANINA YAZ
        supabase.table("analizler").update({
            "ai_on_tani": ai_raporu,
        }).eq("id", kayit_id).execute()
        print(f"[BAŞARILI] Arka plan işlemi tamamlandı ve veritabanı güncellendi! Kayıt ID: {kayit_id}", flush=True)

    except Exception as e:
        print(f"[ARKA PLAN KRİTİK HATA] {str(e)}", flush=True)
        traceback.print_exc()
        try:
            supabase.table("analizler").update({
                "ai_on_tani": f"Analiz sırasında beklenmeyen bir hata oluştu: {str(e)}",
                "durum": "hata"
            }).eq("id", kayit_id).execute()
        except Exception as db_e:
            print(f"[SUPABASE HATA GÜNCELLEME HATASI] {str(db_e)}", flush=True)
    finally:
        # Gemini görsellerini ne olursa olsun bellekten temizle
        for g_img in gemini_gorselleri:
            try:
                g_img.close()
            except Exception:
                pass
        gemini_gorselleri.clear()
        gc.collect()


# ========================================================
# ANA İSTEK YERİ (HASTAYI BEKLETMEYEN HIZLI YANIT)
# ========================================================
@app.post("/on-degerlendirme-json")
async def on_degerlendirme_json(req: DegerlendirmeRequest, background_tasks: BackgroundTasks):
    try:
        if not req.foto1_base64 or not req.foto2_base64 or not req.foto3_base64:
            raise HTTPException(
                status_code=400,
                detail="Analiz için 3 fotoğrafın tamamının yüklenmesi zorunludur."
            )

        guncel_tarih_saat = datetime.now(ISTANBUL_TZ).strftime("%Y-%m-%dT%H:%M:%S%z")
        guncel_tarih_saat = f"{guncel_tarih_saat[:-2]}:{guncel_tarih_saat[-2:]}"

        kayit_verisi = {
            "tc_no": req.tc_no,
            "detay": req.sikayet_detayi,
            "bolge": req.bolge,
            "sure": req.sure,
            "aile_oykusu": req.aile_oykusu,
            "ai_on_tani": "Yapay zeka analiziniz arka planda hazırlanıyor... Raporunuz birazdan burada görünecektir.",
            "durum": "inceliyor",
            "tarih": guncel_tarih_saat
        }

        inserted = supabase.table("analizler").insert(kayit_verisi).execute()
        if not inserted.data:
            raise HTTPException(status_code=500, detail="Veritabanı kaydı oluşturulamadı.")
        kayit_id = inserted.data[0]["id"]

        background_tasks.add_task(arka_planda_analiz_yap, req, kayit_id)

        return {
            "status": "success",
            "supabase_kayit_durumu": "Başarıyla kaydedildi, AI analizi arka planda sürüyor."
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))