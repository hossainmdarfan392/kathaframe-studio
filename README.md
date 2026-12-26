# KathaFrame Studio — মাত্র ৫টি ফাইলের প্রো সেটআপ

চূড়ান্ত Repository নাম: **`kathaframe-studio`**

এই ZIP-এ **ঠিক ৫টি ফাইল** আছে:
1. `index.html` — প্রিমিয়াম Light Studio UI (New Edit-এর ভেতরেই Auto-Subtitle প্রিসেট পিকার, Live Preview, Color Grade, Progress Bar, Watermark, IndexedDB/localStorage রিফ্রেশ ও Offline Queue)
2. `.github/workflows/render.yml` — GitHub Actions ব্যাকএন্ড (`edit_options_json` দিয়ে ৫টি পরিষ্কার input, sequential queue, retry-safe Release cleanup)
3. `worker.py` — প্রো AI + FFmpeg ইঞ্জিন (১৬-ফ্রেম Gemini ভিজুয়াল ম্যাচিং, আসল timestamp সাবটাইটেল, Translation, ৬টি Color Grade LUT, `-14 LUFS` Audio Mastering, Animated Progress Bar, Watermark, `.ass`/`.srt`/`plan.json`)
4. `requirements.txt` — শুধু ২টি প্যাকেজ (`requests`, `python-dotenv`)
5. `README.md` — এই বাংলা সেটআপ ও প্রাইভেসি গাইড

## ৪ ধাপে সেটআপ (GitHub Pages + GitHub Actions)
1. GitHub-এ **`kathaframe-studio`** নামে একটি repository খুলে এই ৫টি ফাইল আপলোড করুন (`.github/workflows/render.yml` ফোল্ডারসহ)।
2. **Settings → Pages → Source:** `Deploy from a branch` → `main` / `/ (root)` চালু করুন।
3. **Settings → Secrets and variables → Actions:** `GEMINI_API_KEY` (এবং চাইলে `GROQ_API_KEY`) যোগ করুন।
4. আপনার লাইভ লিংকে গিয়ে **Repo & Connect** ট্যাবে `owner/kathaframe-studio` ও Fine-grained Token দিন (`Actions: Read & Write`, `Contents: Read & Write`)।

## Refresh ও Offline নোট
- আপনার সব সেটিংস, সাবটাইটেল স্টাইল ও রান হিস্ট্রি `localStorage`-এ এবং আপলোড করা ভিডিও/অডিও ড্রাফট ও পেন্ডিং জব `IndexedDB`-তে সেভ থাকে—তাই পেজ রিফ্রেশ করলেও হারায় না।
- GitHub Token নিরাপদ `sessionStorage`-এ থাকে (ট্যাব রিফ্রেশ করলেও থাকবে, ট্যাব বন্ধ করলে মুছে যাবে)।
- অফলাইনেও স্টাইল বেছে ও ড্রাফট সাজিয়ে **Offline Queue**-তে রাখা যায়; ইন্টারনেট ফিরলে এক ক্লিকে Actions-এ পাঠানো যাবে।

## Privacy নোট
ফ্রি **GitHub Pages**-এর জন্য repo **Public** রাখতে হয়, ফলে GitHub Release-এর ইনপুট ও আউটপুট ভিডিও যে কেউ ডাউনলোড করতে পারবে। ব্যক্তিগত ভিডিওর জন্য **Private Repo** বা **Oracle Cloud Always Free / নিজস্ব VPS**-এ সরাসরি `python3 worker.py` চালান।
