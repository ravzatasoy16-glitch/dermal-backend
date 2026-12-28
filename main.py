import os
import io
import time
import base64
import asyncio
import traceback
import urllib.request
from datetime import datetime, timedelta
from typing import Optional
from fastapi import FastAPI, File, Form, UploadFile, HTTPException, BackgroundTasks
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

class DegerlendirmeRequest(BaseModel):
    tc_no: str
    sikayet_detayi: str
    bolge: str
    sure: str
    aile_oykusu: str
    tarih: Optional[str] = None
    foto1_base64: str
    foto2_base64: Optional[str] = None
    foto3_base64: Optional[str] = None

# ========================================================
# SUNUCUYU UYANIK TUTAN PING SİSTEMİ (YENİ EKLENEN KISIM)
# ========================================================
@app.get("/ping")
def ping_server():
    return {"status": "alive", "message": "Sunucu uyanık!"}

@app.on_event("startup")
async def startup_event():
    async def keep_awake():
        while True:
            await asyncio.sleep(600)  # Her 10 dakikada bir çalışır (600 saniye)
            try:
                # Kendi kendini dışarıdan dürterek uyumasını engeller.
                url = os.getenv("RENDER_URL")
                if url:
                    urllib.request.urlopen(url)
                    print(f"[PING] Sunucu uyanık tutuldu! ({datetime.now()})", flush=True)
                else:
                    print("[PING UYARI] RENDER_URL bulunamadı, ping atılamıyor.", flush=True)
            except Exception as e:
                print(f"[PING HATA] {str(e)}", flush=True)
    
    asyncio.create_task(keep_awake())

# ========================================================
# ARKA PLANDA ÇALIŞACAK DEV FONKSİYON (HASTAYI BEKLETMEYEN KISIM)
# ========================================================
def arka_planda_analiz_yap(req: DegerlendirmeRequest, kayit_id: int):
    try:
        def decode_b64(b64_str):
            if not b64_str:
                return None
            b64_str = b64_str.strip()
            if "," in b64_str:
                b64_str = b64_str.split(",", 1)[1]
            b64_str = "".join(b64_str.split())
            b64_str += "=" * ((4 - len(b64_str) % 4) % 4)
            return base64.b64decode(b64_str)

        image_bytes = decode_b64(req.foto1_base64)
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        input_tensor = transform(image).unsqueeze(0).to(DEVICE)
        
        with torch.no_grad():
            outputs = model(input_tensor)
            probabilities = torch.nn.functional.softmax(outputs[0].float(), dim=0)
            top_prob, top_catid = torch.topk(probabilities, 3)
            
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
            top_3_listesi.append(f"{gercek_isim} (Model Güven Skoru: %{conf})")

        yan_yana_tahminler = ", ".join(top_3_listesi)
        en_yuksek_idx = top_catid[0].item()
        en_yuksek_sinif_adi = AKTIF_SINIFLAR[en_yuksek_idx]

        if en_yuksek_sinif_adi == "diger":
            ai_raporu = (
                "Bu görsel ana hastalık sınıflarımızla eşleşmemiş ve diğer grup kategorisine aittir. "
                "Bu yüzden yapay zeka raporu sunulamamaktadır."
            )
        elif en_yuksek_sinif_adi == "melanoma":
            ai_raporu = (
                "Ön analiz bulguları melanom riski işaret etmektedir. "
                "Teledermatolojik değerlendirme tek başına yeterli olmayıp, "
                "hastanın yüz yüze muayeneye çağrılması ve ileri tetkik planlanması önerilir."
            )
        else:
            prompt = f"""
            Sen hastalarla anlaşılır ve sade bir dille iletişim kuran bir sağlık asistanısın. 
            Amacın, hastanın şikayetlerine ve yapay zeka modelimizin sunduğu ilk 3 yüzdelik tahmin oranına dayanarak hastaya özel, anlaşılır bir ön değerlendirme raporu oluşturmaktır.

            HASTA BİLGİLERİ:
- Şikayet Bölgesi: "{req.bolge}"
- Şikayet Süresi: "{req.sure}"
- Şikayet Detayı: "{req.sikayet_detayi}"
- Aile Öyküsü: "{req.aile_oykusu}"

            YAPAY ZEKA MODELİ TAHMİN ORANLARI:
            {yan_yana_tahminler}

            KATI YAZIM KURALLARI (BUNLARA KESİNLİKLE UYMALISIN):
1. HİÇBİR ŞEKİLDE markdown formatı KULLANMA! (Başlıklar için # işareti, kalın yazmak için ** işareti, listeler için - veya * işareti kesinlikle KULLANILMAYACAK).
2. Ağır tıbbi terimlerden (eritem, deskuamasyon, lezyon, fissür vb.) tamamen uzak dur, halkın anlayacağı son derece sade, günlük ve düz bir Türkçe kullan.
3. Metni sadece 3 adet düz paragraf şeklinde yaz. Asla alt başlık veya maddeleme yapma.
4. Yüzdelik oranları metin içinde KESİNLİKLE yazıyla (örneğin "yüzde yetmiş iki") YAZMA! Oranları daima rakam ve % sembolü ile (örneğin "%72.5") belirt.
5. İlk paragrafta hastanın şikayetini ve yapay zekanın bulgularını doğal bir metin halinde harmanlayarak özetle.
6. İkinci paragrafta cildi rahatlatacak günlük bakım önerileri, çevresel faktörler ve kaçınılması gerekenleri düz metin olarak anlat.
7. Üçüncü (son) paragrafta ise "Bu rapor bir yapay zeka klinik karar destek sistemi tarafından üretilmiş ön değerlendirme metni olup kesin tanı niteliği taşımamaktadır ve nihai tanı ile tedavi planı ancak uzman bir tabip tarafından yapılacak detaylı fiziki muayene sonucunda netleşecektir!" cümlesini kullanarak metni bitir.
            """

            ai_raporu = ""
            basarili_oldu = False
            denenecek_modeller = ['gemini-3.8-flash', 'gemini-3.5-flash-lite', 'gemini-3.1-pro-preview']

            for model_adi in denenecek_modeller:
                if basarili_oldu: break
                print(f"\n[SİSTEM] {model_adi} modeline bağlanılıyor...", flush=True)
                
                for deneme in range(3): 
                    try:
                        response = client.models.generate_content(
                            model=model_adi,
                            contents=[prompt, image]
                        )
                        ai_raporu = response.text.strip()
                        basarili_oldu = True
                        print(f"[BAŞARILI] Rapor {model_adi} modelinden söküp alındı!", flush=True)
                        break 
                        
                    except Exception as e:
                        print(f"[HATA] {model_adi} (Deneme {deneme+1}/3) başarısız oldu. Sebep: {str(e)}", flush=True)
                        if deneme < 2:
                            time.sleep((deneme + 1) * 2)
                        else:
                            print(f"[UYARI] {model_adi} tamamen tıkandı! Yedek modele geçiliyor...", flush=True)
            
            if not basarili_oldu or not ai_raporu:
                ai_raporu = "Yapay zeka analiz merkezimizde geçici bir yoğunluk yaşanmaktadır. Şikayetiniz doktorunuza iletilmiştir."

        # FOTOĞRAFLARI YÜKLEME KISMI
        timestamp = int(time.time())
        foto1_url, foto2_url, foto3_url = None, None, None

        try:
            path1 = f"{req.tc_no}_{timestamp}_f1.jpg"
            supabase.storage.from_("fotograflar").upload(path1, image_bytes, {"content-type": "image/jpeg"})
            foto1_url = supabase.storage.from_("fotograflar").get_public_url(path1)
        except Exception as e:
            print("Foto1 Storage Yükleme Hatası:", e, flush=True)

        if req.foto2_base64:
            try:
                f2_bytes = decode_b64(req.foto2_base64)
                path2 = f"{req.tc_no}_{timestamp}_f2.jpg"
                supabase.storage.from_("fotograflar").upload(path2, f2_bytes, {"content-type": "image/jpeg"})
                foto2_url = supabase.storage.from_("fotograflar").get_public_url(path2)
            except Exception as e:
                print("Foto2 Storage Yükleme Hatası:", e, flush=True)

        if req.foto3_base64:
            try:
                f3_bytes = decode_b64(req.foto3_base64)
                path3 = f"{req.tc_no}_{timestamp}_f3.jpg"
                supabase.storage.from_("fotograflar").upload(path3, f3_bytes, {"content-type": "image/jpeg"})
                foto3_url = supabase.storage.from_("fotograflar").get_public_url(path3)
            except Exception as e:
                print("Foto3 Storage Yükleme Hatası:", e, flush=True)

        # ARKA PLANDA VERİTABANINI GÜNCELLE
        guncellenecek_veri = {
            "ai_on_tani": ai_raporu,
            "foto1": foto1_url,
            "foto2": foto2_url,
            "foto3": foto3_url
        }
        supabase.table("analizler").update(guncellenecek_veri).eq("id", kayit_id).execute()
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


# ========================================================
# ANA İSTEK YERİ (HASTAYI BEKLETMEYEN HIZLI YANIT)
# ========================================================
@app.post("/on-degerlendirme-json")
async def on_degerlendirme_json(req: DegerlendirmeRequest, background_tasks: BackgroundTasks):
    try:
        if not req.foto1_base64:
            raise HTTPException(status_code=400, detail="Fotoğraf verisi alınamadı, lütfen tekrar deneyin.")

        # İŞTE KESİN SAAT ÇÖZÜMÜ: Zamanı standart UTC'ye göre alıp, +3 saat ekliyor ve JavaScript "Buna bir daha saat ekleme!" desin diye açıkça +03:00 formatında damgalıyoruz.
        guncel_tarih_saat = (datetime.utcnow() + timedelta(hours=3)).strftime("%Y-%m-%dT%H:%M:%S+03:00")

        # İŞTE SİHİRLİ DOKUNUŞ 2: Veritabanına "Boş" bir kayıt açıyoruz ki hasta anında cevap alsın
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
        kayit_id = inserted.data[0]["id"] # Oluşan kaydın ID'sini al

        # Arka plan görevini (Background Task) tetikle
        background_tasks.add_task(arka_planda_analiz_yap, req, kayit_id)

        # Hasta 100 saniye beklemesin diye 1 saniye içinde cevabı yapıştırıyoruz!
        return {
            "status": "success",
            "supabase_kayit_durumu": "Başarıyla kaydedildi, AI analizi arka planda sürüyor."
        }   

    except Exception as e:            
        raise HTTPException(status_code=500, detail=str(e))