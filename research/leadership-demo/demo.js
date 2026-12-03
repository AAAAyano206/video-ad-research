'use strict';

const find = (id) => document.getElementById(id);
const source = find('master');
const delivery = find('variant');
const slider = find('timeline');
const play = find('play');
const paintChoice = find('paint-select');
const manifest = window.DEMO_SNAPSHOT;
const fps = 24;
const stepLabels = ['母版与目标', '跟踪与区域', 'H3 潜空间', 'Hypit 交付', '同秒验收'];
const sequences = {
  wheel: {
    source: 'wheel-master.mp4',
    markers: [[24, '1.00 秒 · 车轮接地'], [55, '2.29 秒 · 轮辐转动'], [134, '5.58 秒 · 前后轮放大']],
    receipt: 'wheel-receipt.json',
    steps: [
      ['同一母版，两个轮面换造型', '订单把原来的密细辐改为五组分叉轮辐。车身、轮胎、接地、运镜和原声继续从这条 6 秒母版取得。',
        '<a href="assets/source-master.mp4">打开原始 384 × 256 母版</a>', 'wheel-guide.jpg', '5.58 秒目标引导 · 项目绘制轮辐'],
      ['让新轮辐跟着原车转动', '在母版上标定轮面、轮心和轮拱，逐帧拟合透视。画面中的路面特征给出相位约束，后段从 2.75 秒停止；曲线包含图像估计和运动假设。',
        '<a href="assets/wheel-phase.jpg">打开路面估计与相位曲线</a>', 'wheel-track.jpg', '原片跟踪、保护区与接地点'],
      ['把差值写进被跟踪的轮面', 'ModelArts 让原 H3 VAE 分别读取母版和目标引导，取出潜空间里的差值。临时秩三补偿使轮面边缘更稳定，并用参考补回解码损失的部分细轮辐。采用的隔离解码实际用时 11.027 秒。',
        '<a href="assets/wheel-native.json">原 H3 编解码回执</a>'],
      ['由 Hypit 输出原声成片', '替换片实际构建用时 3.859 秒。母版和替换片两次构建合计六项本地操作，实际原声 PCM 与母版逐样本一致。',
        '<a href="assets/wheel-replacement.mp4">打开 Hypit 成片</a> <a href="assets/wheel-delivery.json">Hypit 实际交付回执</a>'],
      ['盯住轮辐、轮拱和接地', '前轮 52/52、后轮 33/33 个可辨的移动间隔与参考同向。轮拱和接地区域保有母版几何。高倍细看能看到刹车盘纹理比母版平滑。',
        '<a href="assets/wheel-motion.jpg">打开 7 个连续原帧</a>', 'wheel-comparison.jpg', '原片 / Hypit 同秒局部放大'],
    ],
  },
  paint: {
    source: 'paint-master.mp4',
    markers: [[24, '1.00 秒 · 远景'], [95, '3.96 秒 · 门板亮带'], [134, '5.58 秒 · 机盖及车门']],
    receipt: 'paint-receipt.json',
    steps: [
      ['十种车漆 × 十种光色', '冻结同一条 6 秒母版。100 个订单只改车漆与场景光色，保留原车型、司机、环境、运镜和音轨。用右侧菜单切换两条已交付样片。'],
      ['分开处理颜色和反光', '跟踪车身可漆区域，沿用原车门板和机盖的反射运动。共享基准方案保留窗、轮毂和灯缘，按不同漆色控制暗部和高光。'],
      ['共享参考，逐条解码', '原 H3 VAE 把参考编码为可复用的变化，按订单组合车漆和光色潜变量，通过 ModelArts 分别解码 100 条。隔离秩三补偿在研究任务中生效。'],
      ['100 条实文件经过 Hypit', '303 项本地操作完成成片；每条 576 × 384、24 帧每秒、144 帧。外部 Hypit 调用为零，原声逐样本一致。',
        '<a href="https://github.com/AAAAyano206/video-ad-research/releases/tag/paint-grid-20261203">下载已发布的 100 条完整工作台</a>'],
      ['主筛查 100/100，附加压测 75/100', '这 100 条覆盖同一母版的研究验收。在更严格的跨漆色压测下有 75 条通过，商业签收和跨母版迁移还需独立验证。',
        '<a href="assets/paint-receipt.json">打开 100 条验收与文件指纹</a>', 'paint-grid.jpg', '100 条 Hypit 实片的 5.58 秒同帧图'],
    ],
  },
};

let active = 'wheel';
let currentStep = 0;
let desiredTime = 0;
let playing = false;
let raf;

function formatTime(value) {
  return `${value.toFixed(2)} / 6.00 秒`;
}

function updateClock(value) {
  find('time').textContent = formatTime(value);
  slider.value = Math.min(143, Math.round(value * fps));
  slider.setAttribute('aria-valuetext', `${value.toFixed(2)} 秒`);
  document.querySelectorAll('.marker').forEach((button) => {
    button.classList.toggle('selected', Number(button.dataset.frame) === Number(slider.value));
  });
}

function halt() {
  playing = false;
  cancelAnimationFrame(raf);
  source.pause();
  delivery.pause();
  play.textContent = '同步播放';
}

function seek(frame) {
  halt();
  desiredTime = Number(frame) / fps;
  [source, delivery].forEach((video) => {
    if (video.readyState > 0) video.currentTime = desiredTime;
  });
  updateClock(desiredTime);
}

function tick() {
  if (!playing) return;
  desiredTime = source.currentTime;
  if (!delivery.seeking && Math.abs(delivery.currentTime - desiredTime) > .15) delivery.currentTime = desiredTime;
  updateClock(desiredTime);
  raf = requestAnimationFrame(tick);
}

function status(text) {
  const box = find('video-status');
  box.textContent = text;
  box.hidden = !text;
}

function syncPlay() {
  if (playing) return halt();
  if (source.ended || delivery.ended || desiredTime >= 5.99) seek(0);
  if (source.readyState < 1 || delivery.readyState < 1) return status('正在读取本地视频，请稍后再点播放。');
  status('');
  playing = true;
  source.currentTime = desiredTime;
  delivery.currentTime = desiredTime;
  play.textContent = '暂停';
  Promise.all([source.play(), delivery.play()]).then(() => {
    if (playing) raf = requestAnimationFrame(tick);
  }).catch(() => {
    halt();
    status('浏览器未能播放本地视频。可用下方的文件链接直接打开。');
  });
}

function clipSelection() {
  if (active === 'wheel') return {file: 'wheel-replacement.mp4', poster: 'wheel-variant-poster.jpg', title: 'Hypit · 五组分叉轮辐'};
  return manifest.paints.find((clip) => clip.file === paintChoice.value) || manifest.paints[0];
}

function refreshVideos(resetMaster) {
  const clip = clipSelection();
  halt();
  if (resetMaster) {
    desiredTime = 0;
    source.poster = 'assets/master-poster.jpg';
    source.src = `assets/${sequences[active].source}`;
  }
  delivery.poster = `assets/${clip.poster}`;
  delivery.src = `assets/${clip.file}`;
  find('variant-name').textContent = clip.title;
  find('asset-error').hidden = true;
  status('');
  updateClock(desiredTime);
}

function renderStep(index) {
  currentStep = index;
  document.querySelectorAll('.step').forEach((button) => {
    const selected = Number(button.dataset.step) === currentStep;
    button.classList.toggle('active', selected);
    button.setAttribute('aria-pressed', String(selected));
  });
  const [title, description, links, image, alt] = sequences[active].steps[index];
  find('step-view').innerHTML = `<h3>${title}</h3><p>${description}</p>${links ? `<div class="shot-links">${links}</div>` : ''}${image ? `<details class="evidence"${index === 4 ? ' open' : ''}><summary>${alt}</summary><img src="assets/${image}" alt="${alt}" loading="lazy"></details>` : ''}`;
}

function switchSequence(value) {
  active = value;
  document.querySelectorAll('.tab').forEach((tab) => {
    tab.classList.toggle('active', tab.dataset.demo === active);
    tab.setAttribute('aria-pressed', String(tab.dataset.demo === active));
  });
  find('paint-choice').hidden = active === 'wheel';
  const sequence = sequences[active];
  find('markers').replaceChildren(...sequence.markers.map(([frame, label]) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'marker';
    button.dataset.frame = frame;
    button.textContent = label;
    button.addEventListener('click', () => seek(frame));
    return button;
  }));
  find('receipt').textContent = JSON.stringify(manifest.receipts[active], null, 2);
  find('receipt-file').href = `assets/${sequence.receipt}`;
  renderStep(0);
  refreshVideos(true);
}

function initialize() {
  if (!manifest) {
    find('asset-error').hidden = false;
    return;
  }
  paintChoice.replaceChildren(...manifest.paints.map((item) => new Option(item.title, item.file)));
  find('steps').replaceChildren(...stepLabels.map((name, idx) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'step';
    button.dataset.step = idx;
    button.innerHTML = `<span>0${idx + 1}</span><strong>${name}</strong>`;
    button.addEventListener('click', () => renderStep(idx));
    return button;
  }));
  document.querySelectorAll('.tab').forEach((button) => button.addEventListener('click', () => switchSequence(button.dataset.demo)));
  find('open-wheel-job').addEventListener('click', (event) => {
    event.preventDefault();
    if (active !== 'wheel') switchSequence('wheel');
    halt();
    renderStep(1);
    find('step-view').querySelector('details').open = true;
    find('steps').querySelector('[data-step="1"]').focus({preventScroll: true});
    find('steps').scrollIntoView({block: 'start'});
  });
  [source, delivery].forEach((video) => {
    video.addEventListener('loadedmetadata', () => { video.currentTime = desiredTime; });
    video.addEventListener('error', () => { find('asset-error').hidden = false; });
    video.addEventListener('ended', () => { halt(); updateClock(6); });
  });
  slider.addEventListener('input', () => seek(slider.value));
  play.addEventListener('click', syncPlay);
  paintChoice.addEventListener('change', () => refreshVideos(false));
  find('audio').addEventListener('click', (event) => {
    source.muted = !source.muted;
    event.currentTarget.setAttribute('aria-pressed', String(!source.muted));
    event.currentTarget.textContent = source.muted ? '打开原声' : '静音';
  });
  if (manifest.cost) {
    find('cost-cards').replaceChildren(...manifest.cost.cards.map(({title, lines}) => {
      const card = document.createElement('article');
      const heading = document.createElement('h3');
      heading.textContent = title;
      card.append(heading);
      lines.forEach(({heading: label, value}) => {
        const row = document.createElement('p');
        const strong = document.createElement('strong');
        strong.textContent = label;
        row.append(strong, `　${value}`);
        card.append(row);
      });
      return card;
    }));
    find('cost-note').textContent = manifest.cost.note;
  }
  if (manifest.reference) {
    const {files, elapsed} = manifest.reference;
    find('h3-example-source').src = `assets/${files.source}`;
    find('h3-example-result').src = `assets/${files.reference}`;
    find('h3-example-receipt').textContent = `ModelArts 原 H3 Ref2VA · 4 步 · 384 × 256 PNG · 本次端到端取图 ${elapsed.toFixed(3)} 秒。`;
    find('h3-example').hidden = false;
  }
  switchSequence('wheel');
}

initialize();
