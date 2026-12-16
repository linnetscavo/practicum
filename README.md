# Ticket Triage AI
Учебный помощник диспетчера: рекомендации подразделения и приоритета, подтверждение оператором, сохранение исходного прогноза и финального решения.

Все данные синтетические. Реальные исторические обращения отсутствуют. Метрики учебного набора не подтверждают качество службы поддержки, независимая приёмка пока не оценена.

## Материалы проекта
- [README и быстрый запуск](ticket-triage-ai/README.md)
- [Итоговый отчёт](ticket-triage-ai/report.md)
- [Презентация, 14 слайдов](ticket-triage-ai/docs/defense.pptx)
- [Инструкция диспетчера](ticket-triage-ai/docs/user.md)
- [Техническая инструкция](ticket-triage-ai/docs/tech.md)
- [Проверки QA](ticket-triage-ai/qa12/protocol.md)
- [Качество модели](ticket-triage-ai/qa13/synthetic-integrated-v1/summary.json)
- [Результат проверки загрузки в этот репозиторий](ticket-triage-ai/docs/repository-review.md)

## Запуск
Команды выполняются из папки ticket-triage-ai на Python 3.13.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-test.txt
.\.venv\Scripts\python.exe run_demo.py
```

Открыть http://127.0.0.1:8013/. Для автоматических проверок выполнить python check.py и python -m unittest discover -v тем же интерпретатором среды.

Команда: Ким Эвелина, Климова Дарья, Савенкова Юлия. Ответственность и порядок подтверждения личного вклада описаны в документации проекта.
