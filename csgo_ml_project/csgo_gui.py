import customtkinter as ctk
import numpy as np
import joblib
import random

# --- TEMA AYARLARI ---
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

class CSGOPredictorApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("CS:GO Yapay Zeka Maç Tahmin Edici")
        self.geometry("1000x700")

        # --- MODELLERİ VE VERİLERİ YÜKLEME ---
        print("Modeller yükleniyor...")
        self.model = joblib.load('csgo_rf_model.pkl') # Şampiyon model
        self.scaler = joblib.load('csgo_scaler.pkl')  # Çevirmenimiz
        self.X_test_scaled = np.load('X_test_gui.npy')
        self.y_test = np.load('y_test_gui.npy')
        
        self.gercek_sonuc_hafizasi = None 
        self.giris_kutulari = [] 
        
        # --- KUSURSUZ TÜRKÇE LİSTE VE ORİJİNAL İNDEKSLER ---
        self.gui_siralamasi = [
            {'isim': 'CT Zırh Değeri (0 - 5000)', 'orj_idx': 0},
            {'isim': 'CT Kask Sayısı (0 - 5)', 'orj_idx': 1},
            {'isim': 'T Kask Sayısı (0 - 5)', 'orj_idx': 2},
            {'isim': 'CT Defuse (Çözme) Kiti (0 - 5)', 'orj_idx': 3},
            {'isim': 'T Zırh Değeri (0 - 5000)', 'orj_idx': 4},
            {'isim': 'CT Flaş Bombası (0 - 5)', 'orj_idx': 5},
            {'isim': 'CT Hayatta Kalan (0 - 5)', 'orj_idx': 6},
            {'isim': 'CT Sis Bombası (0 - 5)', 'orj_idx': 7},
            {'isim': 'CT AWP Sayısı (0 - 5)', 'orj_idx': 8},
            {'isim': 'T AK-47 Sayısı (0 - 5)', 'orj_idx': 9},
            {'isim': 'Bomba Kurulu Mu? (0: Hayır, 1: Evet)', 'orj_idx': 10},
            {'isim': 'CT M4A4 Sayısı (0 - 5)', 'orj_idx': 11},
            {'isim': 'CT El Bombası (HE) (0 - 5)', 'orj_idx': 12},
            {'isim': 'CT Yanıcı Bomba (0 - 5)', 'orj_idx': 13},
            {'isim': 'CT AK-47 (Düşen) (0 - 5)', 'orj_idx': 14},
            {'isim': 'T Flaş Bombası (0 - 5)', 'orj_idx': 15},
            {'isim': 'CT SG553 Sayısı (0 - 5)', 'orj_idx': 16},
            {'isim': 'T SG553 Sayısı (0 - 5)', 'orj_idx': 17},
            {'isim': 'CT USP-S (Tabanca) (0 - 5)', 'orj_idx': 18},
            {'isim': 'Zaman Baskısı Çarpanı (0 - 115)', 'orj_idx': 33},
            {'isim': 'T AWP Sayısı (0 - 5)', 'orj_idx': 19},
            {'isim': 'T Hayatta Kalan (0 - 5)', 'orj_idx': 20},
            {'isim': 'T Sis Bombası (0 - 5)', 'orj_idx': 21},
            {'isim': 'T USP-S (Düşen) (0 - 5)', 'orj_idx': 22},
            {'isim': 'CT Toplam Para (0 - 80000)', 'orj_idx': 23},
            {'isim': 'T Molotof (0 - 5)', 'orj_idx': 24},
            {'isim': 'T El Bombası (HE) (0 - 5)', 'orj_idx': 25},
            {'isim': 'T Toplam Para (0 - 80000)', 'orj_idx': 26},
            {'isim': 'T M4A4 (Düşen) (0 - 5)', 'orj_idx': 27},
            {'isim': 'T MAC-10 Sayısı (0 - 5)', 'orj_idx': 28},
            {'isim': 'CT AUG Sayısı (0 - 5)', 'orj_idx': 29},
            {'isim': 'CT Molotof (Düşen) (0 - 5)', 'orj_idx': 30},
            {'isim': 'Kalan Süre Saniye (0 - 115)', 'orj_idx': 32},
            {'isim': 'T Glock (Tabanca) (0 - 5)', 'orj_idx': 31}
        ]

        self.feature_sayisi = len(self.gui_siralamasi)
        self.arayuzu_olustur()

    def arayuzu_olustur(self):
        # --- SOL PANEL (Kontrol Merkezi) ---
        self.sol_frame = ctk.CTkFrame(self, width=400)
        self.sol_frame.pack(side="left", fill="y", padx=20, pady=20)

        self.baslik = ctk.CTkLabel(self.sol_frame, text="CS:GO AI TAHMİN", font=ctk.CTkFont(size=24, weight="bold"))
        self.baslik.pack(pady=20)

        self.btn_rastgele = ctk.CTkButton(self.sol_frame, text="🎲 Rastgele Maç Çek", command=self.rastgele_veri_cek, height=40)
        self.btn_rastgele.pack(pady=10, fill="x", padx=20)

        self.btn_tahmin = ctk.CTkButton(self.sol_frame, text="🚀 TAHMİN ET", command=self.tahmin_yap, height=50, fg_color="#b30000", hover_color="#800000")
        self.btn_tahmin.pack(pady=20, fill="x", padx=20)

        self.lbl_tahmin = ctk.CTkLabel(self.sol_frame, text="Yapay Zeka Kararı: Bekleniyor...", font=ctk.CTkFont(size=18))
        self.lbl_tahmin.pack(pady=15)

        self.lbl_gercek = ctk.CTkLabel(self.sol_frame, text="Gerçekte Olan: Bekleniyor...", font=ctk.CTkFont(size=18))
        self.lbl_gercek.pack(pady=15)

        # --- SAĞ PANEL (Kutucuklar) ---
        self.sag_frame = ctk.CTkScrollableFrame(self, label_text="Maç Verileri (Önem Sırasına Göre)")
        self.sag_frame.pack(side="right", fill="both", expand=True, padx=20, pady=20)

        for i, ozellik_dict in enumerate(self.gui_siralamasi):
            kutu_frame = ctk.CTkFrame(self.sag_frame, fg_color="transparent")
            kutu_frame.pack(fill="x", pady=5)
            
            lbl = ctk.CTkLabel(kutu_frame, text=ozellik_dict['isim'], width=240, anchor="w")
            lbl.pack(side="left", padx=5)
            
            kutu = ctk.CTkEntry(kutu_frame, placeholder_text="0")
            kutu.pack(side="right", expand=True, fill="x", padx=10)
            self.giris_kutulari.append(kutu)

    def rastgele_veri_cek(self):
        rastgele_index = random.randint(0, len(self.X_test_scaled) - 1)
        secilen_satir_scaled = self.X_test_scaled[rastgele_index]
        self.gercek_sonuc_hafizasi = self.y_test[rastgele_index]
        
        gercek_sayilar = self.scaler.inverse_transform(secilen_satir_scaled.reshape(1, -1))[0]
        
        for i, ozellik_dict in enumerate(self.gui_siralamasi):
            orj_idx = ozellik_dict['orj_idx'] 
            deger = gercek_sayilar[orj_idx]
            
            self.giris_kutulari[i].delete(0, 'end')
            
            if deger.is_integer() or "sayısı" in ozellik_dict['isim'].lower() or "bomba" in ozellik_dict['isim'].lower(): 
                self.giris_kutulari[i].insert(0, str(int(round(deger))))
            else:
                self.giris_kutulari[i].insert(0, f"{deger:.2f}")
                
        self.lbl_tahmin.configure(text="Yapay Zeka Kararı: Bekleniyor...", text_color="white")
        self.lbl_gercek.configure(text="Gerçekte Olan: Gizlendi 👀", text_color="gray")

    def tahmin_yap(self):
        try:
            orijinal_sirali_veri = np.zeros(self.feature_sayisi)

            for i, kutu in enumerate(self.giris_kutulari):
                deger_str = kutu.get().strip()
                if not deger_str:
                    raise ValueError(f"Tüm kutuları doldurmalısınız!")
                
                deger_float = float(deger_str)
                orj_idx = self.gui_siralamasi[i]['orj_idx']
                orijinal_sirali_veri[orj_idx] = deger_float
            
            veri_hazir = self.scaler.transform(orijinal_sirali_veri.reshape(1, -1))
            
            tahmin = self.model.predict(veri_hazir)[0]
            olasiliklar = self.model.predict_proba(veri_hazir)[0]
            
            kazanan_akim = "CT KAZANIR" if tahmin == 1 else "T KAZANIR"
            tahmin_yuzdesi = olasiliklar[1] if tahmin == 1 else olasiliklar[0]
            renk = "#00ccff" if tahmin == 1 else "#ff9933"
            
            self.lbl_tahmin.configure(text=f"Yapay Zeka Kararı: {kazanan_akim} (%{tahmin_yuzdesi*100:.1f})", text_color=renk)
            
            if self.gercek_sonuc_hafizasi is not None:
                gercek_akim = "CT KAZANDI" if self.gercek_sonuc_hafizasi == 1 else "T KAZANDI"
                gercek_renk = "#00ccff" if self.gercek_sonuc_hafizasi == 1 else "#ff9933"
                durum = "✅ DOĞRU BİLDİ" if tahmin == self.gercek_sonuc_hafizasi else "❌ YANLIŞ BİLDİ"
                self.lbl_gercek.configure(text=f"Gerçekte Olan: {gercek_akim} ({durum})", text_color=gercek_renk)
                
        except ValueError as e:
            hata_mesaji = str(e)
            if "could not convert string to float" in hata_mesaji:
                self.lbl_tahmin.configure(text="⚠️ HATA: Sadece RAKAM girmelisiniz!", text_color="red")
            else:
                self.lbl_tahmin.configure(text=f"⚠️ HATA: {hata_mesaji}", text_color="red")
            self.lbl_gercek.configure(text="", text_color="white")

if __name__ == "__main__":
    app = CSGOPredictorApp()
    app.mainloop()