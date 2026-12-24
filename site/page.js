{
  const $ = id => document.getElementById(id);
  const still = matchMedia('(prefers-reduced-motion:reduce)').matches;

  // The first picture is in the page already. Each press of Generate replays the next one.
  const made = [
    ['mammoth', 'A war party on a mammoth', 'Qwen Image 2.1 Turbo, 8 steps, then upscaled', 'A barbarian chieftain on a woolly mammoth breaks through the wooden wall of a snowy fort'],
    ['city', 'A neon city at night', 'Krea 2 Turbo, 8 steps, then upscaled', 'A lone figure in a neon city at night, with a huge glowing face on a billboard'],
    ['knight', 'A dying knight, admiring the stars', 'A Qwen Image 2.1 model, then upscaled', 'A wounded knight in armour leans against an old tree and looks up at the stars'],
    ['car', 'A lonely abandoned sedan, late at night', 'A MOSS-Image model, then upscaled', 'A rusty car, half under water at night, with lights on the horizon'],
  ];
  const shown = $('shown'), canvas = $('noise'), pen = canvas.getContext('2d');
  const small = document.createElement('canvas'), brush = small.getContext('2d');
  const grain = document.createElement('canvas');
  grain.width = canvas.width; grain.height = canvas.height;
  {
    const g = grain.getContext('2d'), d = g.createImageData(grain.width, grain.height);
    for (let i = 0; i < d.data.length; i += 4) {
      for (let c = 0; c < 3; c++) d.data[i + c] = Math.random() * 256;
      d.data[i + 3] = 255;
    }
    g.putImageData(d, 0, 0);
  }
  const wait = ms => new Promise(r => setTimeout(r, ms));
  let at = 0, busy = false;

  // From coarse and noisy to clear, as in the app.
  function draw(picture, step) {
    const t = step / 8;
    small.width = Math.round(6 * 2 ** (t * 6)); small.height = Math.round(small.width * 0.75);
    brush.drawImage(picture, 0, 0, small.width, small.height);
    pen.globalAlpha = 1;
    pen.imageSmoothingQuality = 'high';
    pen.drawImage(small, 0, 0, canvas.width, canvas.height);
    pen.globalAlpha = 0.92 * (1 - t) ** 1.3;
    pen.save();
    if (step % 2) { pen.translate(canvas.width, canvas.height); pen.rotate(Math.PI); }
    pen.drawImage(grain, 0, 0);
    pen.restore();
  }

  async function run(i) {
    if (busy) return;
    busy = true;
    const [file, words, how, alt] = made[i];
    const next = new Image();
    next.src = `img/${file}.jpg`;
    try {
      await next.decode();
      $('words').textContent = words;
      $('how').textContent = how;
      if (!still) {
        for (let step = 1; step <= 8; step++) {
          draw(next, step);
          canvas.style.opacity = 1;
          $('count').textContent = String(step).padStart(2, '0');
          if (step === 1) { shown.src = next.src; shown.alt = alt; }
          await wait(230);
        }
        canvas.style.opacity = 0;
      } else { shown.src = next.src; shown.alt = alt; }
      at = i;
    } catch { /* The picture that is there stays. */ }
    busy = false;
  }
  $('go').addEventListener('click', () => run((at + 1) % made.length));
  if (!still) run(0);

  const row = $('row');
  const turn = by => row.scrollBy({ left: by * row.clientWidth * 0.7, behavior: still ? 'auto' : 'smooth' });
  $('back').addEventListener('click', () => turn(-1));
  $('next').addEventListener('click', () => turn(1));
  row.addEventListener('keydown', e => {
    const by = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
    if (by) { e.preventDefault(); turn(by); }
  });

  $('slide').addEventListener('input', e => $('pair').style.setProperty('--at', e.target.value + '%'));

  const tabs = [...$('tabs').children];
  for (const tab of tabs) tab.addEventListener('click', () => {
    for (const t of tabs) t.setAttribute('aria-pressed', t === tab);
    $('screen').src = `img/${tab.dataset.i}.jpg`;
    $('screen').alt = `Artmancer: ${tab.textContent}`;
    $('about').textContent = tab.dataset.t;
  });
}
