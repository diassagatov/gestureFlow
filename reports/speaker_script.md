# GestureFlow: текст выступления

Как пользоваться:
- **Say** — что говорить вслух (по-английски, простыми фразами). Этот же текст вставлен в заметки к слайдам (в PowerPoint: Вид → Режим докладчика).
- **Что это значит** — объяснение по-русски, чтобы вы понимали, о чём говорите, и могли ответить своими словами.
- Полный текст — около 1 600 слов, это **~11–12 минут** в спокойном темпе + 1–2 минуты демо. Если дают меньше, пропускайте слайды, помеченные *(можно пропустить)*.

В конце — список вероятных вопросов с ответами.

---

## Slide 1 — Title (~20 s)

**Say:**
> Good afternoon. My project is GestureFlow: controlling a presentation with hand gestures in front of an ordinary webcam.
> In the concept phase I proposed the idea. Today I will show the research behind it, the comparison of models, and a working application.

**Что это значит:** просто представление. Ключевая мысль: «концепт → исследование → рабочее приложение».

---

## Slide 2 — Problem & Research Questions (~50 s)

**Say:**
> The problem: when you present, you are tied to the laptop or a clicker.
> The hard part is not recognising a gesture once. The hard part is never firing a command by accident, because speakers move their hands all the time.
> So my key metric is the false-trigger rate: how often a normal hand movement is mistaken for a command.
> I asked four questions. First, how much does machine learning help compared to simple rules and colour detection. Second, do heavy image networks beat light models on hand landmarks. Third, which preprocessing steps matter and how much data is needed. Fourth, does the full system reach the concept target of more than 90% correct triggers in live use.

**Что это значит:**
- *False-trigger rate (FTR)* — доля случаев, когда рука **без команды** распознана как команда. Это «слайд переключился сам». Для пульта это хуже, чем пропуск.
- Четыре вопроса — это структура всей презентации: на каждый будет ответ на слайде выводов.

---

## Slide 3 — Final Architecture (~45 s)

**Say:**
> The pipeline has five steps. The webcam gives a frame. Google MediaPipe finds 21 points of the hand skeleton. I normalise these points so that position, distance and left or right hand do not matter. A LightGBM classifier decides which gesture it is. Finally, a state machine decides whether to press a key.
> Four gestures: one finger is Next, the V sign is Previous, OK starts the slideshow, the rock sign ends it.
> The main change since the concept: instead of hand-written geometry rules I now use a trained classifier. The rules fired by mistake on 17% of normal poses, the classifier on 0.7%.

**Что это значит:**
- *MediaPipe Hands* — готовая нейросеть Google, которая по картинке выдаёт 21 точку руки (запястье, суставы, кончики пальцев). Её я не обучал, использую как есть.
- *Нормализация* — сдвигаем точки так, чтобы запястье было в (0,0), и делим на размер ладони. Тогда неважно, где рука в кадре и далеко ли она.
- *LightGBM* — градиентный бустинг: много маленьких деревьев решений, каждое исправляет ошибки предыдущих. Быстрый и точный на табличных данных.
- *State machine (FSM)* — логика «держи жест 0,5 секунды, потом пауза». Подробно на слайде 11.

---

## Slide 4 — Data (~50 s)

**Say:**
> For training I used HaGRID version 2, a public dataset with 1.3 million annotated hands from about 64 thousand people. It already contains the MediaPipe points, so I did not need to download the 1.5 terabytes of images.
> I sampled 64 thousand hands. The four command gestures keep their labels. Everything else, all 30 other gestures and hands without a gesture, became the class "other". This includes look-alikes like two fingers together or an upside-down V sign. That makes the test hard on purpose.
> Important for honesty: training and test contain different people. I checked it: only 2 people out of 64 thousand appear in both. So all results are on people the model has never seen.

**Что это значит:**
- *HaGRID* — датасет от SberDevices, опубликован на конференции WACV 2024. Вы использовали его разметку с готовыми точками руки.
- *«other»* — класс «не команда». Модель должна научиться молчать. Туда специально включены похожие жесты, чтобы проверка была строгой.
- *Разделение по людям (subject-disjoint)* — если один и тот же человек есть и в обучении, и в тесте, модель «узнаёт» его руку и результат завышен. У нас такого почти нет.
- Две картинки справа: сверху — сколько примеров каждого класса; снизу — «средняя рука» каждого жеста после нормализации.

---

## Slide 5 — Methods (~45 s)

**Say:**
> I compared five families of models, from simple to complex.
> First, the non-AI baseline from my concept: skin colour detection and counting fingers by the contour.
> Second, geometry rules: decide for each finger if it is straight or bent, then use a table.
> Third, classical machine learning: k-nearest neighbours, logistic regression, SVM, random forest and LightGBM.
> Fourth, small neural networks on the hand points.
> Fifth, image networks — MobileNet, ResNet and EfficientNet — that look at the picture of the hand directly.
> All models were tuned only on the validation set and evaluated once on the test set, with the same metrics: F1, false-trigger rate, speed for one hand, and model size.

**Что это значит:**
- *Validation / test* — на валидации подбирали настройки, тест открыли один раз в конце. Так нельзя «подогнать» результат под тест.
- *macro-F1* — средняя по классам метрика, сочетающая точность и полноту. 100% = идеально. «macro» значит, что каждый класс весит одинаково.
- *Latency for one hand* — время на один кадр, как в живом приложении, а не на пачку.
- *k-NN* — ищет похожие примеры. *Logistic regression* — линейная модель. *SVM* — ищет границу между классами. *Random forest* — голосование многих деревьев. *MLP* — простая нейросеть из нескольких слоёв.

---

## Slide 6 — Results: Learned Models vs Rules (~50 s)

**Say:**
> Here are all landmark models on 15 thousand test hands. Green is the selected model, red is the rule baseline.
> Every trained model beats the rules. The best, LightGBM, reaches 99.3% F1.
> The right chart is more important: accidental commands. Rules: 17%. LightGBM: 0.7%. That is 24 times fewer wrong slide changes.
> The "full" models use extra features I designed, like joint angles and fingertip distances. They help weak models most, for example logistic regression.

**Что это значит:**
- Левый график — точность, правый — ложные срабатывания (шкала логарифмическая, поэтому разница визуально сжата: 17% против 0,7%).
- *[raw]* — только 42 координаты. *[full]* — плюс 40 придуманных признаков: углы суставов, расстояния между кончиками пальцев, направление пальцев.
- Главная цифра слайда: **в 24 раза меньше случайных команд**.

---

## Slide 7 — Where the Rules Fail (~35 s) *(можно пропустить)*

**Say:**
> The confusion matrices show where errors happen. On the left, the rules: the bottom row is "other", and many of those poses are classified as "one". A pointing finger or three fingers can satisfy the rule table.
> On the right, LightGBM: almost everything is on the diagonal. The remaining errors are mostly a command recognised as "other". That only delays a slide, it never changes it wrongly.

**Что это значит:**
- *Матрица ошибок*: строка — правильный ответ, столбец — что сказала модель. Диагональ = верно.
- У правил 523 «не-команды» из 5 440 приняты за «one» — отсюда 17% ложных срабатываний.
- Ошибка «команда → other» безопасна (просто надо подержать руку ещё), ошибка «other → команда» опасна.

---

## Slide 8 — Pixels vs Landmarks (~50 s)

**Say:**
> Now the question: are image networks better? I downloaded a separate image set and tested all approaches on exactly the same 1,500 hands.
> The colour baseline from my concept, in red, gets only 20% F1. Skin colour also matches faces, arms and warm backgrounds. My concept expected 65 to 70%; on real varied photos it is much lower.
> The best image network, ResNet-18, gets 97%, needs 33 milliseconds and 43 megabytes.
> Landmark models trained on the same 2,000 images already get about 99%. MediaPipe removes background, lighting and skin colour before classification, so the classifier needs much less data.
> The lower blue bars are the full end-to-end test, where I run MediaPipe myself on the whole frame. It found the hand in 93.5% of frames; misses are the main error source.

**Что это значит:**
- *Оранжевые* — CNN по картинке руки. *Синие* — модели по точкам. *Красный* — без ИИ.
- *Equal data* — честное сравнение: модели по точкам и CNN учились на одних и тех же 2 000 картинках.
- *End-to-end* — полный путь: свой MediaPipe по всему кадру 720p, и если руку не нашли, это считается ошибкой. Поэтому там ~94% вместо ~99%.
- Вывод: точки лучше пикселей для этой задачи и в разы дешевле.
- Важно: бейзлайн по цвету получил вырезанную руку «бесплатно», то есть условия ему даже облегчили — и всё равно 20%.

---

## Slide 9 — Accuracy vs Speed (~35 s) *(можно пропустить)*

**Say:**
> This chart puts accuracy against speed. Top-left is best: accurate and fast.
> I fixed the selection rule before looking at test results: at most 5 milliseconds at the 95th percentile, at most 10 megabytes, then the best F1 minus false-trigger rate.
> MediaPipe already takes about 16 milliseconds per frame, so the classifier adds only about one millisecond. Random forest and k-NN are accurate but too slow. The image networks, the orange squares, are 9 to 36 times slower.

**Что это значит:**
- *p95* — 95% вызовов быстрее этого времени. Важно для плавности: редкие «подвисания» тоже считаются.
- Правило выбора задано заранее, чтобы не выбирать модель «под тест».
- Размер кружка = размер модели в памяти.

---

## Slide 10 — Ablations & Data Size (~45 s)

**Say:**
> Ablation means removing one step to see if it matters.
> Two of my preprocessing steps fix image distortion and mirror left hands into one form. Removing both of them raises false triggers for both models: from 0.70 to 0.92% for LightGBM and from 0.72 to 1.12% for the neural network. Removing only one of them gives changes within statistical noise, so the two steps partly cover each other.
> The learning curves below show the effect of data: with 424 hands the false-trigger rate is 4.3%, with 42 thousand it is 0.66%. That is why a large public dataset was worth it.

**Что это значит:**
- *Aspect fix* — MediaPipe делит x на ширину, а y на высоту картинки. На вытянутом фото рука «сплющена». Я узнал настоящий размер каждой картинки и вернул пропорции.
- *Chirality canon* — отражаем руку так, чтобы левая и правая выглядели одинаково.
- *Augmentation* — при обучении случайно поворачиваем и растягиваем руку, чтобы модель была устойчивее.
- *В пределах шума* — разница меньше, чем случайный разброс метрики (~0,1 п.п. при 5 440 примерах). Я это честно говорю, а не выдаю за улучшение.
- Нижние графики — чем больше данных, тем меньше ложных срабатываний.

---

## Slide 11 — Accidental Trigger Filter (~50 s)

**Say:**
> The classifier works frame by frame. The state machine turns that into keystrokes.
> A command fires only if the same gesture is held with at least 80% confidence: half a second for Next and Previous, 0.8 seconds for Start and End, as in my concept. After firing there is a one-second cooldown, and you must lower your hand before the same command can fire again. So holding a finger up never skips several slides.
> I also found a real bug during live testing. The V sign needed two or three seconds to fire. Frame logs showed the model was 100% confident, so the problem was in the state machine: it measured the hold time only inside a sliding window and could almost never reach the threshold. I fixed it and added a test at random frame rates. On the same recording it now fires after half a second.

**Что это значит:**
- *Состояния*: IDLE (ничего) → ARMING (жест держат, растёт полоска) → FIRE (нажали клавишу) → COOLDOWN (1 с ничего не нажимается) → LOCKED (ждём, пока опустите руку).
- *Баг*: время удержания считалось внутри окна длиной 0,5 с и физически не могло стать ≥ 0,5 с, кроме случайных совпадений. Нашли по покадровому логу: уверенность 1,00, а срабатывания нет → виновата логика, а не модель.
- Это хороший пример инженерной работы: тестирование нашло проблему, лог локализовал, тест защищает от повторения.

---

## Slide 12 — Live Evaluation (~45 s)

**Say:**
> Finally, the live test with a laptop webcam, following the concept protocol. The app asked for 120 random commands, 30 per gesture. A trial counts as correct only if the requested command fires within four seconds.
> Result: 93.3% overall, above the 90% target. Next and Previous reached 97%, End 93%. Start, the OK sign, was weakest at 87%: the thumb-index ring is often partly hidden from a frontal camera. Most errors were misses, not wrong commands.
> Then I talked for three minutes with natural gestures and no commands: only one false trigger.

**Что это значит:**
- Это **ваш** тест, который вы прошли. 120 попыток, 112 верных.
- *2,4 с* — от появления подсказки на экране до срабатывания, включая время прочитать и поднять руку. Сам фильтр добавляет 0,5 / 0,8 с.
- Честно говорите про OK: 87% < 90%. Общая цель выполнена, по одному жесту — нет. Это лучше сказать самому, чем ждать вопроса.

---

## Slide 13 — The Application (~30 s, затем демо)

**Say:**
> The application is one file: double-click run.bat. On the first start it installs everything by itself. Then click into PowerPoint and use gestures. A small window shows the skeleton, the recognised gesture and a progress bar. Ctrl+Alt+P pauses it.
> Mappings and thresholds are in a config file, and the project has automated tests for the normalisation, the state machine, key sending and a full scripted presentation.
> Let me show it.

**Что это значит:** здесь переходите к демо (см. ниже). `config.yaml` — где менять клавиши и пороги. Тесты запускаются `run.bat test`.

**Демо (1–2 мин):**
1. Заранее запустите `run.bat`, окно предпросмотра в углу экрана.
2. Кликните в PowerPoint с этой презентацией (не в режиме показа).
3. 👌 OK → начнётся показ. ☝️ → следующий слайд, ✌️ → предыдущий. 🤘 → выход из показа.
4. Если что-то пошло не так — `Ctrl+Alt+P` (пауза) и продолжайте клавиатурой. Не нервничайте: «this is exactly the 7% of misses we measured».

---

## Slide 14 — Concept Targets vs Achieved (~35 s)

**Say:**
> Comparing with my concept. Target: more than 90% live; achieved 93.3% overall, with OK as the weakest gesture at 87%. Offline accuracy is 99.2% on unseen people. The colour baseline turned out much weaker than expected, 24% accuracy instead of 65 to 70%. The 0.8-second hold, CPU-only processing and the planned stack were kept; the whole frame takes about 17 milliseconds.

**Что это значит:** «OVERALL MET» жёлтым — потому что общая цель выполнена, а OK по отдельности ниже 90%. У цветового бейзлайна нет отметки: это не цель, а сравнение (там 24% — accuracy, на слайде 8 было 20% — это F1, обе цифры верны).

---

## Slide 15 — Conclusion (~40 s)

**Say:**
> To answer my four questions.
> One: learning reduces accidental commands 24 times compared with rules, and colour detection does not work on real scenes.
> Two: landmark models beat image networks, even with the same training images, and are many times cheaper.
> Three: the amount of data matters most; my normalisation steps help together but each alone is within noise.
> Four: the live test reached 93.3% correct commands with one false trigger in three minutes.
> Next steps: test with more people and rooms, add swipe gestures with a sequence model, and handle small, distant hands better.

**Что это значит:** повтор ответов на Q1–Q4 со слайда 2. *Sequence model* — модель, которая смотрит на несколько кадров подряд (нужна для свайпов, т.к. это движение, а не поза).

---

## Slide 16 — Add-on: Open-Palm Swipes (~50 s)

**Say:**
> As an extra feature I added swipes. Show an open palm and move it quickly to the left for Next, or to the right for Previous, like turning a page.
> No new model was needed. The open-palm check reuses the finger geometry from the rule baseline: the four long fingers must be straight. On the HaGRID test hands this check is true for 100% of open-hand gestures and for 0% of my command gestures, so it never collides with them.
> A swipe fires when the palm centre moves at least 18% of the frame width within 0.6 seconds, and the movement is mostly horizontal. Slow drifts, a palm held still or raising the hand do not fire.
> After a swipe there is a one-second cooldown, so the hand moving back is ignored.
> On the right you see how it is wired into the pipeline. It runs next to the static-gesture state machine, on the same landmarks, and the two block each other: after one command, neither can fire for a second. So one movement never changes two slides. It is covered by 22 automated tests.

**Что это значит:**
- *Open palm* — четыре длинных пальца прямые (угол в суставе > 140°), большой палец не важен. Это та же функция `finger_states`, что в бейзлайне на правилах, отдельную модель не обучали.
- *Palm centre* — среднее запястья и четырёх костяшек: эти точки не дёргаются, когда шевелятся пальцы. Координаты в долях ширины кадра, поэтому порог не зависит от разрешения камеры.
- *18% ширины за 0,6 с* — быстрое широкое движение. Медленный дрейф руки во время речи не срабатывает.
- *Код справа*: сначала обычный FSM (`trigger.update`), затем детектор свайпа. `block(t)` — взаимная блокировка: если сработал жест, свайп 1 с не сработает, и наоборот.
- Честно: свайпы проверены синтетическими тестами и на HaGRID (детектор ладони), но в живом тесте на 120 команд они не участвовали. Если спросят — так и говорите.
- Направление настраивается в `config.yaml` (`left` / `right`), описание — `docs/swipe_gestures.md`.

---

## Slide 17 — Thank you (~5 s)

**Say:**
> Thank you. I am happy to take questions.

---

# Вероятные вопросы и ответы

**1. Why not just use the rules from your concept? 99% vs 94% does not look like a big difference.**
> F1 is close, but the false-trigger rate is not: 17% versus 0.7%. For a remote control, a wrong slide change is the error the audience sees, so that is the number that matters.

*Смысл:* F1 похожи, но ложные срабатывания отличаются в 24 раза.

**2. Did you train MediaPipe?**
> No. MediaPipe Hands is a pre-trained Google model that gives the 21 hand points. I trained the classifier on top of those points and the trigger logic.

**3. Is 99% realistic? Maybe the test is too easy.**
> The test uses 15 thousand hands from people not seen in training, and the negative class includes look-alike gestures. The live test is the realistic number: 93.3%, mainly because MediaPipe sometimes does not find the hand.

*Смысл:* 99% — классификатор при найденной руке; 93% — вся система вживую. Обе цифры честные, они измеряют разное.

**4. Why LightGBM and not the neural network?**
> I fixed a selection rule before seeing the test: speed under 5 ms, size under 10 MB, then best F1 minus false-trigger rate. LightGBM had the best score. The MLP was a close second.

**5. Why did the image CNNs lose?**
> They must learn to ignore background, lighting and skin colour from only 2,000 images. MediaPipe already removes all that, so a small model on points needs less data and is 9 to 36 times faster.

**6. What about other people, other cameras, bad light?**
> Offline, the test covers thousands of different people and conditions from HaGRID. The live test is one person and one webcam, which is a limitation I state in the report. The app has a tool to record your own samples and fine-tune.

**7. Why is OK the weakest gesture?**
> The ring between thumb and index finger is often partly hidden when the palm faces the camera, so the model is less confident and the trigger does not fire in time. It fails safe: a miss, not a wrong command.

**8. What happens if I just wave my hand while talking?**
> The state machine needs the same gesture held for half a second with high confidence. In three minutes of natural talking there was one false trigger.

**9. Does it work with Google Slides?**
> Yes, Next and Previous are arrow keys. Google Slides starts the slideshow with Ctrl+F5, which you set in config.yaml.

**10. Why 0.5 s and 0.8 s?**
> 0.8 s comes from the concept for Start and End, because opening or closing the slideshow by accident is worse. Next and Previous are used often, so 0.5 s keeps them responsive.

**11. What was the hardest part?**
> The accidental-trigger problem, as predicted in the concept. Including a real bug in the state machine that I found with frame logs during live testing.

**12. How long does it take per frame?**
> About 16 ms for MediaPipe and about 1 ms for the classifier on a laptop CPU, no GPU.

---

## Ключевые цифры (шпаргалка)

| Что | Цифра |
|---|---|
| Датасет | HaGRIDv2: 1,3 млн рук, 64 тыс. человек; выборка 64 080 рук |
| Тест | 15 440 рук незнакомых людей |
| LightGBM | F1 99,26%, ложные срабатывания 0,70%, ~1 мс |
| Правила | F1 93,9%, ложные срабатывания 17,0% → в 24 раза хуже |
| Цвет кожи | F1 20% (accuracy 24%) |
| Лучшая CNN | ResNet-18: 97,0%, 33 мс, 43 МБ |
| MediaPipe | ~16 мс на кадр 720p, нашёл руку в 93,5% кадров |
| Живой тест | 93,3% из 120; one 97%, peace 97%, rock 93%, ok 87%; 1 ложное за 3 мин |
| FSM | 0,5 с (Next/Prev), 0,8 с (Start/End), кулдаун 1 с, порог 0,8 |
