# AI Gallery — Yerel (Offline) Yapay Zeka Destekli Fotoğraf Galeri Yöneticisi

**AI Gallery**, bilgisayarınızdaki fotoğraf klasörlerini **orijinal dosyaları kopyalamadan** ve **buluta yüklemeden** tamamen yerel (offline) olarak tarayan, düzenleyen ve yapay zeka ile (yüz tanıma/kümeleme, görsel içi metin/OCR arama, anlamsal arama, benzer kare temizliği) analiz eden modern bir galeri yönetim uygulamasıdır.

---

## Temel Özellikler

### Otomatik, Kopyalamasız ve Çapraz Platform Tarama
- **Sıfır Orijinal Kopyalama:** Bilgisayardaki fotoğraflar container içine salt-okunur (`/host_home:ro`) bağlanır; orijinal dosyalar `storage/originals/` içine kopyalanmaz, değiştirilmez ve galeri içinden silindiğinde diskteki gerçek dosyaya dokunulmaz.
- **İşletim Sistemi ve Dil Bağımsız Klasör Keşfi:** Linux (`~/.config/user-dirs.dirs`), macOS ve Windows üzerinde `Pictures` / `Resimler`, `Desktop` / `Masaüstü`, `Downloads` / `İndirilenler`, `DCIM`, `Camera Roll`, `OneDrive*`, `Dropbox` ve macOS `Photos Library.photoslibrary/originals` yollarını otomatik tespit eder.
- **Akıllı Filtreleme:** Kod projelerini (`.git`, `package.json`, `pyproject.toml`, `requirements.txt`, `manage.py`, `data.yaml` vb.), makine öğrenmesi veri setlerini (`dataset`, `yolo`, `coco`), önbellekleri (`node_modules`, `.cache`), macOS `._*` dosyalarını ve küçük ikonları (`< 10 KB`) otomatik hariç tutar; `Desktop`/`Downloads` altında derinlik sınırı (`max_depth=2`) uygularken `Pictures`/`Resimler` altını tam derinlikte tarar.
- **Artımlı ve Öncelikli Tarama:** Değişmeyen dosyaları `(file_size, mtime_ns)` üzerinden hash hesaplamadan atlar, en yeni fotoğrafları önce kuyruğa alır ve taşınan/silinen dosyaları senkronize tutar.
- **Opsiyonel Manuel İçe Aktarma:** Standart klasörler dışındaki harici disk veya özel klasörler için istemci tarafı SHA-256 tekrar kontrolü yapan sürükle-bırak / klasör seçici (`Library & Sync`) bulunur.

### Yüksek Performanslı Medya ve AI Hattı (CPU Dostu)
- **Tek Seferde Streaming Thumbnail & BlurHash:** `pyvips` (`libvips`) ile orijinal görsel yalnızca bir kez okunarak `1080px` WebP üretilir; `300px` ızgara küçük resmi ve `BlurHash` yer tutucusu bu önizlemeden türetilir.
- **Kalıcı EXIF ve RAW Önizleme:** Worker ömrü boyunca açık kalan `PyExifTool` (`-stay_open True`) ile hızlı EXIF okuma ve RAW dosyalardan gömülü JPEG önizleme çıkarma.
- **Yüz Tespiti ve Kişi Kümeleme (`InsightFace` + `pgvector` HNSW):**
  - `buffalo_sc@480` ve `allowed_modules=["detection", "recognition"]` ile düşük RAM ve yüksek CPU hızı.
  - Kişi isimlendirme, birden fazla kişiyi birleştirme, *"Seçili kişilerin birlikte olduğu kareler"* filtresi, istenmeyen yüz/kişi kümelerini fotoğraflara dokunmadan tekli veya toplu silme.
  - Kullanıcı dostu **Regroup Faces** ön ayarları (**Strict**, **Balanced**, **Flexible**) ve isimlendirilmiş kişileri koruma seçeneği.
- **Görsel İçi Metin (OCR) Arama (`RapidOCR` + PostgreSQL `GIN`):** Ekran görüntülerindeki, belgelerdeki ve tabelalardaki metinleri çıkarır; Lightbox yan panelinde kopyalanabilir metin olarak sunar.
- **Anlamsal Arama & Benzer Kare Temizliği (`FastEmbed` CLIP):** İsteğe bağlı (`AI_ENABLE_SEMANTIC=True`) doğal dil görsel araması ve ardışık benzer kareleri yan yana kıyaslayıp toplu temizleme ekranı.

### Modern Galeri Arayüzü
- **Sanal Izgara (`@tanstack/react-virtual`):** Binlerce fotoğrafı tarihe göre gruplanmış biçimde, `BlurHash` önizlemeleriyle tarayıcıyı dondurmadan listeler.
- **Detaylı Filtreleme (`Filters`):** Hızlı filtre hapları (`All | ★ Favorites | Text | People`), tarih aralığı ve yıl kısayolları, fotoğraftaki yüz sayısına göre seçim (`0`, `1`, `2`, `3+` veya tam sayı girişi) ve klasör filtresi.
- **Lightbox & Albümler:** Klavye ok tuşlarıyla gezinme, `1080px` / orijinal yakınlaştırma, EXIF/OCR çekmecesi, orijinal indirme ve özel albüm yönetimi.
- **Temiz Arayüz + Geliştirici Paneli:** Altyapı telemetrisi (`PostgreSQL`, `pgvector`, `Redis`, AI kuyruk sayaçları) ve yeniden işleme (`Reprocess`) araçları ana galeriden ayrılıp `Library & Sync` altındaki katlanabilir **Developer & System Diagnostics** bölümüne toplanmıştır.

---

## Mimari Genel Bakış

```mermaid
flowchart LR
    Host["Bilgisayar Klasorleri\n(Pictures / Desktop / Downloads)"] -->|":ro mount (/host_home)"| Ingest["worker_ingest\n(Scan + Beat + pyvips + ExifTool)"]
    Browser["React Web Arayuzu\n(localhost:5173 / 3000)"] <-->|REST JSON API| Backend["Django REST API\n(localhost:8000)"]
    Backend --> DB["PostgreSQL 16 + pgvector\n(HNSW + GIN)"]
    Backend --> Redis["Redis 7\n(Broker + Scan State + Locks)"]
    Redis --> Ingest
    Ingest -->|1080px WebP| Faces["worker_faces\n(InsightFace + Clustering)"]
    Ingest -->|1080px WebP| OCR["worker_ocr\n(RapidOCR)"]
    Faces --> DB
    OCR --> DB
    Ingest --> Storage["storage/\n(thumbs_300, thumbs_1080, models)"]
```

---

## Teknoloji Yığını

| Katman | Teknolojiler |
| --- | --- |
| **Backend** | Python 3.12, Django 5.1.4, Django REST Framework 3.15.2, Gunicorn |
| **Veritabanı & Kuyruk** | PostgreSQL 16 + `pgvector` 0.3.6 (`HNSW` & `GIN`), Redis 7, Celery 5.4.0 (+ Beat) |
| **Medya İşleme** | `pyvips` (`libvips`), `PyExifTool`, `Pillow`, `blurhash-python` |
| **AI / ML (ONNX CPU)** | `insightface` 0.7.3 (`buffalo_sc`), `rapidocr-onnxruntime` 1.4.4, `fastembed` 0.10.0 (`CLIP ViT-B-32`) |
| **Frontend** | React 18.3, Vite 6, `@tanstack/react-query` 5, `@tanstack/react-virtual` 3, Axios, `blurhash` |
| **Altyapı** | Docker & Docker Compose v2 |

---

## Proje Klasör Yapısı

Proje iki bağımsız Git deposu ve kökte birleştirici bir `docker-compose.yml` ile yapılandırılmıştır:

```text
AI-Gallery-Project/
├── docker-compose.yml                  # Backend + Frontend tek komutla baslatma (include)
├── PROJECT.md                          # Mimari standartlar ve faz plani
├── README.md                           # Bu dokuman
│
├── ai-gallery-backend/                 # [GIT REPO 1] Django + Celery + PostgreSQL
│   ├── Dockerfile
│   ├── docker-compose.yml              # postgres, redis, backend, worker_ingest, worker_faces, worker_ocr
│   ├── requirements.txt
│   ├── .env.example
│   ├── config/                         # Django settings, urls, celery
│   ├── apps/
│   │   ├── gallery/                    # Photo, Album modelleri, library_scanner, media, exif, storage, REST API
│   │   │   ├── management/commands/    # scan_library yonetim komutu
│   │   │   └── services/               # library_scanner.py, media.py, exif.py, storage.py
│   │   └── ai_pipeline/                # Face, PersonCluster, soyut arayuzler, ONNX adaptorleri, kumeleme
│   └── storage/                        # Git disi (thumbs_300/, thumbs_1080/, originals/, models/)
│
└── ai-gallery-frontend/                # [GIT REPO 2] React + Vite Web Uygulamasi
    ├── Dockerfile
    ├── docker-compose.yml              # frontend (dev: 5173) & frontend-prod (nginx: 3000)
    ├── nginx.conf
    ├── package.json
    ├── .env.example
    └── src/
        ├── api/                        # UI'dan bagimsiz saf JS API istemcisi (photos, people, albums, upload)
        ├── hooks/                      # TanStack Query hook'lari
        ├── components/                 # TopBar, Sidebar, VirtualPhotoGrid, Lightbox, DropZone, SelectionToolbar
        ├── pages/                      # GalleryPage, PeoplePage, AlbumsPage, SimilarFramesPage, ImportPage
        ├── utils/                      # blurhash.js
        └── styles/                     # global.css (Obsidian-Indigo tema)
```

---

## Kurulum ve Hızlı Başlangıç

### Gereksinimler
- **Docker** ve **Docker Compose v2** (Linux'ta Docker Engine, Windows/macOS'ta Docker Desktop)
- Ekstra Python, Node.js, PostgreSQL veya Redis kurulumu **gerekmez**.

### 1. Tüm Sistemi Ayağa Kaldırma (Önerilen)
Proje kök klasöründe (`AI-Gallery-Project/`) tek komut yeterlidir (`.env` dosyaları yoksa varsayılan ayarlarla otomatik başlar):

```bash
docker compose up -d
```

- **Web Arayüzü (Dev):** `http://localhost:5173`
- **Backend API:** `http://localhost:8000`
- **Sağlık Kontrolü:** `http://localhost:8000/api/health/`

Production Nginx arayüzünü (`3000` portu) kullanmak için:

```bash
docker compose --profile prod up -d
```

### 2. İşletim Sistemine Göre Otomatik Klasör Bağlama
`ai-gallery-backend/docker-compose.yml` dosyası kullanıcının ev dizinini otomatik olarak salt-okunur bağlar:

```yaml
- ${HOST_HOME:-${HOME:-${USERPROFILE:-./storage}}}:/host_home:ro
```

- **Linux / macOS:** `$HOME` otomatik bağlanır.
- **Windows (PowerShell / CMD):** `%USERPROFILE%` otomatik bağlanır.
- **Özel bir kök klasör bağlamak isterseniz:** `HOST_HOME=/yol/fotograflar docker compose up -d` şeklinde ezebilirsiniz.

Backend ayağa kalktığında `python manage.py migrate` ve `python manage.py scan_library --enqueue` otomatik çalışır; ardından `worker_ingest` içindeki Celery Beat belirlenen aralıklarla (`AUTO_SCAN_INTERVAL_SECONDS=300`) yeni fotoğrafları izlemeye devam eder.

### 3. Servisleri Durdurma
Veritabanı ve önbellek volume'larını koruyarak durdurmak için:

```bash
docker compose down
```

---

## Ortam Değişkenleri

Özel ayarlar yapmak için `.env.example` dosyalarını `.env` olarak kopyalayıp düzenleyebilirsiniz:

### Backend (`ai-gallery-backend/.env.example`)

| Değişken | Varsayılan | Açıklama |
| --- | --- | --- |
| `BACKEND_HOST_PORT` | `8000` | Backend HTTP portu |
| `POSTGRES_HOST_PORT` | `5433` | Host üzerinden PostgreSQL portu |
| `CORS_ALLOWED_ORIGINS` | `http://localhost:5173,...3000` | İzin verilen frontend adresleri |
| `AUTO_SCAN_ENABLED` | `True` | Periyodik otomatik klasör taramasını açar/kapatır |
| `AUTO_SCAN_INTERVAL_SECONDS` | `300` | Otomatik tarama aralığı (saniye) |
| `HOST_HOME_ROOT` | `/host_home` | Container içinde taranacak ana dizin |
| `AUTO_SCAN_ROOTS` | *(boş)* | Ek taranacak klasörler (virgülle ayrılmış) |
| `LIBRARY_SCAN_MIN_FILE_BYTES` | `10240` | Yoksayılacak minimum dosya boyutu (10 KB) |
| `LIBRARY_SCAN_PRUNE_MISSING` | `True` | Diskten silinen `LOCAL_SCAN` kayıtlarını temizler |
| `CELERY_INGEST_CONCURRENCY` | `2` | Medya/thumbnail worker süreç sayısı |
| `CELERY_FACES_CONCURRENCY` | `1` | Yüz analizi worker süreç sayısı |
| `CELERY_OCR_CONCURRENCY` | `1` | OCR worker süreç sayısı |
| `AI_CPU_THREADS` | `4` | ONNX Runtime CPU iş parçacığı sayısı |
| `AI_ENABLE_FACES` | `True` | Yüz tespiti ve kümeleme |
| `AI_ENABLE_OCR` | `True` | Görsel içi metin (OCR) analizi |
| `AI_ENABLE_SEMANTIC` | `False` | CLIP anlamsal arama embedding üretimi |
| `FACE_MODEL_NAME` | `buffalo_sc` | InsightFace modeli (`buffalo_sc` hızlı, `buffalo_l` yüksek doğruluk) |
| `FACE_DET_SIZE` | `480` | Yüz tespit giriş çözünürlüğü |
| `FACE_CLUSTER_DISTANCE_THRESHOLD` | `0.58` | Varsayılan yüz kümeleme kosinüs mesafe eşiği |

### Frontend (`ai-gallery-frontend/.env.example`)

| Değişken | Varsayılan | Açıklama |
| --- | --- | --- |
| `VITE_API_BASE_URL` | `http://localhost:8000` | Backend REST API taban adresi |
| `VITE_DEV_PORT` | `5173` | Vite geliştirme sunucusu portu |
| `VITE_UPLOAD_CONCURRENCY` | `3` | Manuel yükleme eşzamanlı istek sınırı |

---

## REST API Özeti

Tüm listeleme uçları **Cursor-Based Pagination** kullanır.

### Sistem & Kütüphane Tarama
- `GET /api/health/` — Veritabanı, `pgvector` ve Redis sağlık durumu
- `GET /api/gallery/library/status/` — Keşfedilen bilgisayar klasörleri ve canlı tarama durumu
- `POST /api/gallery/library/scan/` — Asenkron kütüphane taramasını kuyruğa alır (`202 Accepted`)
- `GET /api/gallery/ai-status/` — Medya ve AI işleme kuyruk sayaçları
- `GET /api/gallery/filter-options/` — Kütüphanedeki yıllar, klasörler ve kamera listesi

### Fotoğraflar & Medya
- `GET /api/gallery/photos/` — Birleşik galeri akışı. Desteklenen filtreler:
  - `search` (dosya adı, klasör yolu, OCR metni), `semantic_query`, `ocr_query`
  - `favorite=true`, `has_text=true`, `has_faces=true`, `album=<uuid>`, `persons=<uuid1,uuid2>`
  - `date_from=YYYY-MM-DD`, `date_to=YYYY-MM-DD`
  - `face_count=<n>`, `min_faces=<n>`, `max_faces=<n>`
  - `orientation=landscape|portrait|square`, `folder=<ad>`, `camera=<model>`, `sort=newest|oldest`
- `GET / PATCH / DELETE /api/gallery/photos/<photo_id>/` — Detay, favorileme ve silme
- `GET /api/gallery/photos/<photo_id>/thumb/<300|1080>/` — WebP küçük resim
- `GET /api/gallery/photos/<photo_id>/original/[?download=1]` — Orijinal dosya görüntüleme / indirme
- `POST /api/gallery/photos/bulk-favorite/` & `POST /api/gallery/photos/bulk-delete/`
- `POST /api/gallery/photos/reprocess/` — Hatalı/bekleyen veya tüm fotoğrafları yeniden AI kuyruğuna alma
- `GET /api/gallery/photos/semantic-search/?q=...` & `GET /api/gallery/photos/similar/?threshold=0.90`
- `POST /api/gallery/check-hashes/` & `POST /api/gallery/upload/` — Manuel toplu yükleme ve SHA-256 tekrar kontrolü

### Kişiler & Albümler
- `GET /api/gallery/people/` — Fotoğraf sayısına göre sıralı kişi kümeleri
- `GET / PATCH / DELETE /api/gallery/people/<cluster_id>/` — Kişi detayı, isimlendirme ve fotoğraflara dokunmadan kişi/yüz silme
- `POST /api/gallery/people/bulk-delete/` — Toplu kişi/yüz silme
- `POST /api/gallery/people/merge/` — Seçili kişi kümelerini birleştirme
- `POST /api/gallery/people/recluster/` — Seçilen hassasiyet eşiği (`threshold`, `reset_all`) ile yeniden gruplama
- `GET /api/gallery/faces/<face_id>/crop/` — `180x180` WebP yüz kırpıntısı
- `GET / POST /api/gallery/albums/`, `GET / PATCH / DELETE /api/gallery/albums/<album_id>/`, `POST /api/gallery/albums/<album_id>/photos/`

---

## Yönetim Komutları ve Testler

### Manuel Kütüphane Tarama (CLI)
```bash
# Asenkron olarak Celery kuyruguna atar
docker exec ai_gallery_backend python manage.py scan_library --enqueue

# Senkron olarak dogrudan calistirir ve JSON ozet basar
docker exec ai_gallery_backend python manage.py scan_library
```

### Backend Testleri
```bash
docker exec ai_gallery_backend python manage.py test apps.gallery.tests apps.ai_pipeline.tests
```

### Frontend Production Build Kontrolü
```bash
docker exec ai_gallery_frontend npm run build
```

---

## Performans ve Kaynak Yönetimi Notları
- İş yükleri üç izole Celery kuyruğuna bölünmüştür: `ingest_fast`, `ai_faces` ve `ai_ocr`.
- `CELERY_WORKER_PREFETCH_MULTIPLIER=1` ve varsayılan düşük worker sayıları (`ingest=2`, `faces=1`, `ocr=1`, `AI_CPU_THREADS=4`) sayesinde 16 GB RAM'li makinelerde bile sistem Swap'a düşmeden (~1.2 GB toplam container belleğiyle) akıcı çalışır.
- Daha yüksek yüz tanıma doğruluğu istenirse `.env` içinde `FACE_MODEL_NAME=buffalo_l` yapılabilir (varsayılan `buffalo_sc` CPU'da ~10x daha hızlıdır).
- Belirli bir klasörün taramadan tamamen hariç tutulması için o klasörün içine boş bir `.ai-gallery-ignore` dosyası koymanız yeterlidir.
