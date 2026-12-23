const page = JSON.parse(document.getElementById("page-data").textContent);
const $ = (id) => document.getElementById(id);
const form = $("form");
const result = document.querySelector(".result");
const names = ["Age", "Height", "Weight", "Duration", "Heart_Rate", "Body_Temp"];
const units = { Heart_Rate: "bpm", Body_Temp: "°C" };
const BIN = 10; // each bar covers 10 kcal

let actualCalories = null; // known only while an example is unchanged
let hasResult = false;
let requestId = 0;

// ---------- chart ----------
const bars = [];
for (let start = 0; start < 320; start += BIN) {
  const count = page.counts.slice(start, start + BIN).reduce((a, b) => a + b, 0);
  const bar = document.createElement("div");
  bars.push({ start, count, bar });
}
const tallest = Math.max(...bars.map((b) => b.count));
const captionText = $("caption").textContent;
for (const { start, count, bar } of bars) {
  bar.style.setProperty("--h", (100 * count) / tallest + "%");
  bar.addEventListener("mouseenter", () => {
    $("caption").textContent = `${start} to ${start + BIN - 1} kcal: ${count.toLocaleString("en")} workouts`;
  });
  $("chart").append(bar);
}
$("chart").addEventListener("mouseleave", () => ($("caption").textContent = captionText));

function colourBars(calories) {
  for (const { start, bar } of bars) bar.classList.toggle("reached", calories !== null && start <= calories);
}

// ---------- form ----------
const slider = (name) => form.querySelector(`[data-for="${name}"]`);

function setError(name, text) {
  $("error-" + name).textContent = text || "";
  $("field-" + name).classList.toggle("invalid", Boolean(text));
  const inputs = form.querySelectorAll(`[name="${name}"]`);
  inputs.forEach((i) => i.setAttribute("aria-invalid", text ? "true" : "false"));
}

function syncSlider(name) {
  const value = $(name).value;
  slider(name).classList.toggle("unset", value === "");
  if (value !== "") slider(name).value = value;
}

// Heart rate and temperature depend on workout length, so show the usual values
function updateHints() {
  const minutes = $("Duration").value === "" ? null : Math.round($("Duration").value);
  const usual = page.usual[minutes];
  for (const name of ["Heart_Rate", "Body_Temp"]) {
    const [low, high] = usual ? usual[name] : page.seen[name];
    $("hint-" + name).textContent = usual
      ? `${low} to ${high} ${units[name]} is usual for ${minutes} min`
      : `${low} to ${high} ${units[name]} in the data`;
  }
}

function changed(name) {
  setError(name, "");
  actualCalories = null;
  requestId++; // ignore an answer that is still on its way
  if (name === "Duration") updateHints();
  if (hasResult) {
    result.classList.add("stale");
    $("message").textContent = "You changed the form. Press Predict to update.";
    $("actual").hidden = true;
    $("warnings").hidden = true;
  }
}

for (const name of names) {
  $(name).addEventListener("input", () => { syncSlider(name); changed(name); });
  slider(name).addEventListener("input", () => {
    $(name).value = slider(name).value;
    slider(name).classList.remove("unset");
    changed(name);
  });
}
form.querySelectorAll("[name=Gender]").forEach((r) => r.addEventListener("change", () => changed("Gender")));

let lastExample = -1;
$("example").addEventListener("click", () => {
  let i;
  do i = Math.floor(Math.random() * page.examples.length); while (i === lastExample);
  lastExample = i;
  const example = page.examples[i];
  form.querySelector(`[name=Gender][value=${example.Gender}]`).checked = true;
  changed("Gender");
  for (const name of names) {
    $(name).value = example[name];
    syncSlider(name);
    changed(name);
  }
  actualCalories = example.Calories;
  form.requestSubmit();
});

// ---------- predict ----------
form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const id = ++requestId;
  const actual = actualCalories;
  const data = Object.fromEntries(new FormData(form));
  $("predict").disabled = true;
  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(data),
    });
    const answer = await response.json();
    if (id !== requestId) return;
    ["Gender", ...names].forEach((n) => setError(n, answer.errors?.[n]));
    if (answer.errors) {
      const first = ["Gender", ...names].find((n) => answer.errors[n]);
      form.querySelector(`[name="${first}"]`).focus();
      return;
    }
    showResult(answer, actual);
  } catch {
    if (id !== requestId) return;
    if (hasResult) result.classList.add("stale");
    $("message").textContent = "The server did not answer. Check that app.py is still running, then press Predict again.";
    $("actual").hidden = true;
    $("warnings").hidden = true;
  } finally {
    $("predict").disabled = false;
  }
});

function showResult(answer, actual) {
  hasResult = true;
  result.classList.remove("stale");
  $("calories").textContent = answer.calories.toFixed(1);
  $("message").textContent = `More than ${answer.percent_below}% of the workouts in the dataset.`;
  $("actual").hidden = actual === null;
  if (actual !== null) $("actual").textContent = `The measured value for this example was ${actual} kcal.`;
  $("warnings").replaceChildren(...answer.warnings.map((text) => {
    const li = document.createElement("li");
    li.textContent = text;
    return li;
  }));
  $("warnings").hidden = answer.warnings.length === 0;
  colourBars(answer.calories);
  if (window.innerWidth <= 860) result.scrollIntoView({ block: "nearest" });
}

// The browser may keep old values after a refresh
names.forEach(syncSlider);
updateHints();
