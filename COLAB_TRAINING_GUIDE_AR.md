# تدريب EALPR على Colab من Chrome

التدريب هيبقى على Google Colab في Chrome عادي، وانتِ هتختاري GPU بنفسك.

## مين يعمل إيه؟

- أداة الـAI في VS Code تجهز Notebook التدريب `.ipynb` وتحطه في فولدر `notebooks/` في المشروع.
- انتِ تفتحي الـNotebook في Colab من Chrome.
- انتِ تختاري GPU وتشغّلي الـCells.
- بعد التدريب، تنزّلي الأوزان والنتائج على جهازك وتحطي الأوزان في `models/`.

الأداة مش هتتحكم في Chrome أو حساب Google بتاعك. هي تجهز الكود، وانتِ تشغّليه.

## خطوات كل موديل

1. افتحي Chrome وادخلي على `https://colab.research.google.com`.
2. افتحي Notebook التدريب من GitHub أو ارفعيه من جهازك:
   - من Colab: **File → Open notebook → GitHub** أو **Upload**.
3. قبل تشغيل أي Cell، اختاري GPU:
   - **Runtime → Change runtime type**
   - **Hardware accelerator: T4 GPU** لو متاح، أو أي GPU متاح في الحساب.
   - **Save**
4. شغّلي Cell التأكد من GPU. لازم يطلع اسم كارت الشاشة و`torch.cuda.is_available()` تبقى `True`.
5. شغّلي الـCells بالترتيب، أو **Runtime → Run all** لو الـNotebook مجهز لكده.
6. الـNotebook هينزّل Dataset EALPR، يجهز Train/Validation، ويدرّب الموديل.
7. تابعي Train/Validation Metrics. لو Validation وقف يتحسن، Early Stopping هيوقف ويحتفظ بأفضل Checkpoint.
8. في الآخر، الـNotebook هيجهز ملفات التنزيل: الأوزان `best.pt` بعد إعادة تسميتها، ونتائج التقييم، وإعدادات التدريب.
9. نزّلي الملفات على جهازك وحطي الأوزان في فولدر `models/` في مشروع VS Code.
10. ارفعي Notebook والنتائج النصية على GitHub، لكن ما ترفعيش Dataset أو أوزان `.pt` أو أسرار.

## Notebooks المطلوبة

```text
notebooks/
  01_dataset_audit.ipynb
  02_train_plate_detector.ipynb
  03_train_char_detector.ipynb
  04_train_char_classifier.ipynb
```

كل Notebook لازم يكون واضح من أوله: الهدف، المدخلات، خطوات التشغيل، والمخرجات اللي هتنزل على الجهاز. ولازم يلتزم بملف `05_ACCURACY_AND_OVERFITTING.md`.

## مهم

- اختاري GPU قبل ما تبدأي تشغيل، لأن تغيير Runtime بعد الشغل ممكن يمسح حالة الجلسة.
- احفظي Checkpoints المهمة على Google Drive أثناء التدريب عشان لو Colab فصل.
- ما تقفليش تبويب Chrome أثناء التدريب.
- لو طلع Error، انسخي نصه أو خدي Screenshot وابعتيه للأداة أو هنا قبل ما تغيّري إعدادات التدريب.
