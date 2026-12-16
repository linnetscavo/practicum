# Как загрузить обновление
Использовать архив ticket-triage-ai-practicums-10-14.zip. В нём папка ticket-triage-ai и корневая .github с проверкой сборки. Старые архивы не требуются. Модели создаются командой python run_demo.py, рабочая база и персональные данные в архив не включены.

## Через сайт GitHub
1. Распаковать ZIP средствами Windows.
2. Открыть корень https://github.com/linnetscavo/practicum/tree/main. Загрузка начинается из корня репозитория, где уже видна ticket-triage-ai.
3. Add file → Upload files. Перетащить распакованную папку ticket-triage-ai целиком и дождаться списка загруженных файлов. Проверить путь ticket-triage-ai/README.md. Вложение ticket-triage-ai/ticket-triage-ai недопустимо.
4. Выбрать Create a new branch и имя practicum-10-14, ввести Integrate ticket triage MVP and practicum evidence и сохранить Commit changes. Открыть Pull Request в main.
5. Проверить скрытые файлы. Если .github не загрузилась, в корне ветки нажать Add file → Create new file, ввести .github/workflows/check.yml и вставить содержимое одноимённого файла архива. Так же обновить ticket-triage-ai/.gitignore из архива, если браузер его пропустил. Для каждого файла использовать ту же ветку.
6. Во вкладке Actions дождаться Check ticket triage. При ошибке открыть лог, исправить причину и повторить. Локальная успешная проверка не означает, что удалённый CI уже выполнен.
7. Передать PR Савенковой Юлии для самостоятельной проверки по qa11/review.md. После фактического ревью и успешного CI объединить PR. README, backlog и остальные документы обновляются вместе со всем содержимым папки.

Надпись Add some files to include in this commit означает, что файлы ещё не добавлены. В таком состоянии Commit changes не сохранит обновление. Сначала перетащить распакованные файлы и дождаться завершения загрузки.

## Через локальный Git
В собственной копии репозитория создать ветку practicum-10-14. Скопировать поверх папку ticket-triage-ai и корневую .github из архива, просмотреть изменения, выполнить проверки из docs/tech.md, сделать commit и push ветки. Затем открыть PR. Не копировать models, runs, .venv и tickets.db из рабочей установки.

Дополнительный project-history.bundle содержит отдельную локальную учебную историю реконструкции №11 с техническим автором Codex automation. Это не история исходного GitHub-репозитория. При необходимости изучить её отдельно командой git clone -b refactor/ticket-input project-history.bundle history-demo. Не заменять ею существующую историю и не выполнять force push.
