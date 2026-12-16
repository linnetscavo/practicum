const el = id => document.getElementById(id);
async function api(method, path, body) {
  const response = await fetch(path, {method, headers: {"Content-Type":"application/json"},
    body: body === undefined ? undefined : JSON.stringify(body)});
  const data = await response.json();
  if (!response.ok) throw Error(response.status + " · " + JSON.stringify(data.detail));
  return data;
}
function path() {
  const id = Number(el("tid").value);
  if (!Number.isSafeInteger(id) || id < 1) throw Error("Укажите номер существующей заявки");
  return "/tickets/" + id;
}
async function show() {
  const ticket = await api("GET", path());
  el("subject").value = ticket.subject;
  el("text").value = ticket.text;
  const p = ticket.prediction;
  el("recommendation").textContent = p ?
    "Подразделение: " + p.department + "\nПриоритет: " + p.priority +
    "\nВерсия: " + p.model_version + "\nОценки: " + JSON.stringify(p.scores) : "Прогноза пока нет";
  el("decision").textContent = ticket.decision ?
    "Подразделение: " + ticket.decision.department + "\nПриоритет: " + ticket.decision.priority +
    "\nДежурный: " + ticket.decision.author + "\nСохранено: " + ticket.decision.saved_at : "Решение пока не сохранено";
  for (const key of ["department","priority"]) el(key).value = ticket.decision?.[key] ?? p?.[key] ?? "";
  el("author").value = ticket.decision?.author ?? "";
  history.replaceState(null, "", "?id=" + ticket.id);
  return "Открыта заявка № " + ticket.id;
}
function bind(id, task) {
  el(id).onclick = async () => {
    const buttons = [...document.querySelectorAll("button")];
    buttons.forEach(button => button.disabled = true);
    el("message").className = "";
    try { el("message").textContent = await task(); }
    catch (error) { el("message").className = "error"; el("message").textContent = error.message; }
    finally { buttons.forEach(button => button.disabled = false); }
  };
}
bind("create", async () => {
  const ticket = await api("POST", "/tickets", {subject:el("subject").value, text:el("text").value});
  el("tid").value = ticket.ticket_id;
  return show();
});
bind("open", show);
bind("predict", async () => { await api("POST", path()+"/predict"); return show(); });
bind("save", async () => {
  await api("PUT", path()+"/decision", {department:el("department").value,
    priority:el("priority").value, author:el("author").value});
  await show();
  return "Решение сохранено";
});
async function start() {
  const lists = await api("GET", "/options");
  for (const key of ["department","priority"]) {
    el(key).add(new Option("Выберите значение", ""));
    for (const label of lists[key]) el(key).add(new Option(label,label));
  }
  const health = await api("GET", "/health");
  el("environment").textContent = (health.mode === "SYNTHETIC" ? "Учебные синтетические данные · " : "Версия · ") + health.model_version;
  const id = new URLSearchParams(location.search).get("id");
  if (id) { el("tid").value = id; el("message").textContent = await show(); }
}
start().catch(error => { el("message").className="error"; el("message").textContent=error.message; });
