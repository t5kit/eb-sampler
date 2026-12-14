// Draws a few sampling steps: each step unmasks a different number of tokens.
// Tokens of `def add(a, b): return a + b` ; order[i] = step at which token i is unmasked.
function drawSteps(el, opts = {}) {
  const toks  = ["def", "add", "(", "a", ",", "b", ")", ":", "return", "a", "+", "b"];
  const order = [1, 2, 1, 1, 1, 1, 1, 1, 2, 3, 2, 3];
  const steps = 3;
  for (let s = 1; s <= steps; s++) {
    const row = document.createElement("div");
    row.className = "row";
    const lab = document.createElement("div");
    lab.className = "steplabel";
    lab.textContent = `call ${s}`;
    row.appendChild(lab);
    let n = 0;
    toks.forEach((t, i) => {
      const c = document.createElement("div");
      const st = order[i];
      c.className = "cell " + (st < s ? "old" : st === s ? "new" : "masked");
      c.textContent = st <= s ? t : "";
      if (st === s) n++;
      row.appendChild(c);
    });
    if (opts.counts) {
      const k = document.createElement("div");
      k.className = "count";
      k.innerHTML = `<b>+${n}</b> token${n > 1 ? "s" : ""}`;
      row.appendChild(k);
    }
    el.appendChild(row);
  }
}
