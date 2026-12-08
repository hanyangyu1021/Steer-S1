(() => {
  'use strict';
  const C = window.STEER_CONTENT;
  if (!C) return;
  const $ = s => document.querySelector(s);
  const $$ = s => Array.from(document.querySelectorAll(s));
  const el = (tag, cls, txt) => {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (txt !== undefined) n.textContent = txt;
    return n;
  };
  const validURL = v => {
    try { const u = new URL(v, location.href); return ['http:', 'https:'].includes(u.protocol); }
    catch { return false; }
  };
  const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  document.documentElement.classList.add('js');

  /* ---------------------------------------------------------------- Links & Authors */
  Object.entries(C.links || {}).forEach(([k, url]) => {
    if (!url || !validURL(url)) return;
    $$(`[data-resource="${k}"]`).forEach(a => {
      a.href = url; a.hidden = false; a.target = '_blank'; a.rel = 'noopener noreferrer';
    });
    $$(`[data-pending="${k}"]`).forEach(n => { n.hidden = true; });
  });

  if (C.authors?.length) {
    const auEl = $('#authors');
    auEl.replaceChildren(...C.authors.map((a, i) => {
      const span = el('span', 'author-item');
      const label = el(a.url && validURL(a.url) ? 'a' : 'span', 'author-name', a.name);
      if (label.tagName === 'A') { label.href = a.url; label.target = '_blank'; label.rel = 'noopener noreferrer'; }
      span.append(label);
      const marks = [
        ...(a.affiliation ? a.affiliation.split(',').map(t => el('span', 'au-aff', t.trim())) : []),
        ...Array.from(a.note || '').map(t => el('span', 'au-role', t))
      ];
      if (marks.length) {
        const sup = el('sup');
        marks.forEach((m, k) => { if (k) sup.append(','); sup.append(m); });
        span.append(sup);
      }
      if (i < C.authors.length - 1) span.append(document.createTextNode(','));
      return span;
    }).flatMap((n, i) => (i ? [document.createTextNode(' '), n] : [n])));

    $('#affiliations').replaceChildren(...C.affiliations.map((name, i) => {
      const s = el('span', 'aff-item');
      s.append(el('sup', 'au-aff', String(i + 1)), document.createTextNode(name));
      return s;
    }));

    if (C.authorNote?.length) {
      const note = el('p', 'author-note');
      C.authorNote.forEach(([mk, tx]) => {
        const s = el('span');
        s.append(el('sup', 'au-role', mk), document.createTextNode(tx));
        note.append(s);
      });
      $('#affiliations').after(note);
    }
  }
  $('#copyright-year').textContent = String(new Date().getFullYear());

  /* ---------------------------------------------------------------- 5-Card KPI Strip */
  const kpiStrip = $('#kpi-strip');
  (C.kpis || []).forEach(k => {
    const card = el('div', 'kpi-card');
    card.dataset.tone = k.tone || 'teal';
    card.append(el('strong', '', k.value), el('b', '', k.label), el('span', '', k.sub));
    kpiStrip.append(card);
  });

  /* ---------------------------------------------------------------- Opening Cover Reel & Fullscreen Film */
  const stageVideo = $('.stage-video');
  let stageHeld = reduced;
  if (reduced) { stageVideo.removeAttribute('autoplay'); stageVideo.pause(); }
  else if ('IntersectionObserver' in window) {
    new IntersectionObserver(([e]) => {
      e.isIntersecting && !stageHeld ? stageVideo.play().catch(() => {}) : stageVideo.pause();
    }, {threshold: 0.05}).observe(stageVideo);
  }
  const stageToggle = $('#stage-toggle');
  const syncStage = () => {
    stageToggle.dataset.state = stageVideo.paused ? 'paused' : 'playing';
    stageToggle.setAttribute('aria-label', stageVideo.paused ? 'Play opening video' : 'Pause opening video');
  };
  stageToggle.addEventListener('click', () => {
    if (stageVideo.paused) { stageHeld = false; stageVideo.play().catch(() => {}); }
    else { stageHeld = true; stageVideo.pause(); }
  });
  stageVideo.addEventListener('play', syncStage);
  stageVideo.addEventListener('pause', syncStage);
  syncStage();

  if (!reduced) {
    stageVideo.addEventListener('timeupdate', () => {
      const d = stageVideo.duration;
      if (d) stageVideo.classList.toggle('seam', stageVideo.currentTime > d - 0.42);
    });
  }

  // Overview player: automatically switches to YouTube if content.js sets youtubeId, otherwise plays self-hosted Web MP4
  const ytId = (C.youtubeId || '').trim() || ((C.links.video || '').match(/(?:youtu\.be\/|v=)([\w-]{11})/) || [])[1] || '';
  const ovWrap = $('#overview-player');
  const ovVideo = $('#overview-video');
  const ytEmbedUrl = (startSec = 0, autoplay = false) => {
    const params = new URLSearchParams({rel: '0', playsinline: '1'});
    if (autoplay) params.set('autoplay', '1');
    if (startSec > 0) params.set('start', String(Math.floor(startSec)));
    return `https://www.youtube.com/embed/${ytId}?${params.toString()}`;
  };
  let ovIframe = null;
  if (ytId) {
    ovWrap.innerHTML = `<iframe src="${ytEmbedUrl(0, false)}" title="Steer-S1 Full Demo Video" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share; fullscreen" referrerpolicy="strict-origin-when-cross-origin" allowfullscreen></iframe>`;
    ovIframe = ovWrap.querySelector('iframe');
  }

  // Chapter buttons (works for both YouTube embed & self-hosted fallback)
  const chBar = $('#chapter-bar');
  const fmtTime = s => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;
  if (ytId && ovIframe) {
    const chBtns = (C.videoChapters || []).map((ch, idx) => {
      const b = el('button', 'chapter-btn');
      b.type = 'button';
      if (idx === 0) b.classList.add('is-active');
      b.append(el('span', '', fmtTime(ch.time)), document.createTextNode(ch.label));
      b.addEventListener('click', () => {
        ovIframe.src = ytEmbedUrl(ch.time, true);
        chBtns.forEach((c, k) => c.classList.toggle('is-active', k === idx));
      });
      chBar.append(b);
      return b;
    });
    const ytOut = el('a', 'chapter-btn');
    ytOut.href = C.links?.video || `https://youtu.be/${ytId}`;
    ytOut.target = '_blank';
    ytOut.rel = 'noopener noreferrer';
    ytOut.append(el('span', '', 'YouTube'), document.createTextNode('Open ↗'));
    chBar.append(ytOut);
  } else if (ovVideo) {
    const chBtns = (C.videoChapters || []).map(ch => {
      const b = el('button', 'chapter-btn');
      b.type = 'button';
      b.append(el('span', '', fmtTime(ch.time)), document.createTextNode(ch.label));
      b.addEventListener('click', () => {
        ovVideo.currentTime = ch.time;
        ovVideo.play().catch(() => {});
      });
      chBar.append(b);
      return {btn: b, time: ch.time};
    });
    ovVideo.addEventListener('timeupdate', () => {
      const t = ovVideo.currentTime;
      let activeIdx = 0;
      chBtns.forEach((c, idx) => { if (t >= c.time - 0.3) activeIdx = idx; });
      chBtns.forEach((c, idx) => c.btn.classList.toggle('is-active', idx === activeIdx));
    });
  } else {
    chBar.hidden = true;
  }

  // Fullscreen Theater Film Dialog
  const film = $('#film'), filmBox = $('#film-box');
  let heldBeforeFilm = false;
  const openFilm = () => {
    heldBeforeFilm = stageHeld; stageHeld = true; stageVideo.pause();
    if (!ytId && ovVideo && !ovVideo.paused) ovVideo.pause();
    if (ytId) {
      filmBox.innerHTML = `<iframe src="${ytEmbedUrl(0, true)}" title="Steer-S1 Full Video" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share; fullscreen" referrerpolicy="strict-origin-when-cross-origin" allowfullscreen></iframe>`;
    } else {
      filmBox.innerHTML = `<video src="assets/videos/overview.mp4?v=14" poster="assets/videos/overview.webp?v=14" controls autoplay playsinline></video>`;
    }
    film.classList.remove('is-closing');
    film.showModal();
    document.body.classList.add('no-scroll');
  };
  const closeFilm = () => {
    if (!film.open) return;
    const end = () => { film.close(); film.classList.remove('is-closing'); filmBox.innerHTML = ''; };
    if (reduced) end(); else { film.classList.add('is-closing'); setTimeout(end, 260); }
  };
  film.addEventListener('close', () => {
    document.body.classList.remove('no-scroll');
    filmBox.innerHTML = '';
    stageHeld = heldBeforeFilm;
    if (!stageHeld && scrollY < innerHeight) stageVideo.play().catch(() => {});
  });
  film.addEventListener('cancel', e => { e.preventDefault(); closeFilm(); });
  film.querySelector('.film-x').addEventListener('click', closeFilm);
  film.addEventListener('click', e => { if (e.target === film) closeFilm(); });
  $$('[data-film-open]').forEach(b => b.addEventListener('click', openFilm));

  /* ---------------------------------------------------------------- Cover -> Title One-Flip & Floating Nav */
  const hero = $('#top'), nav = $('.nav');
  const heroTop = () => hero.getBoundingClientRect().top + scrollY;
  const setNav = () => nav.classList.toggle('is-hidden', scrollY < heroTop() - 120);
  addEventListener('scroll', setNav, {passive: true});
  addEventListener('resize', setNav);
  setNav();

  let flipping = false;
  const flipTo = top => {
    flipping = true;
    scrollTo({top, behavior: reduced ? 'auto' : 'smooth'});
    const done = () => { flipping = false; removeEventListener('scrollend', done); };
    addEventListener('scrollend', done);
    setTimeout(done, 850);
  };
  const flip = dir => {
    const y = scrollY, h = heroTop();
    if (dir > 0 && y < h - 2) { flipTo(h); return true; }
    if (dir < 0 && y > 0 && y <= h + 2) { flipTo(0); return true; }
    return false;
  };
  addEventListener('wheel', e => {
    if (e.ctrlKey || Math.abs(e.deltaY) < 4) return;
    if (flipping) { if (scrollY <= heroTop() + 2) e.preventDefault(); return; }
    if (flip(Math.sign(e.deltaY))) e.preventDefault();
  }, {passive: false});
  let touchY = null;
  addEventListener('touchstart', e => { touchY = e.touches[0].clientY; }, {passive: true});
  addEventListener('touchmove', e => {
    if (touchY === null) return;
    const dy = touchY - e.touches[0].clientY;
    if (flipping) { if (scrollY <= heroTop() + 2) e.preventDefault(); return; }
    if (Math.abs(dy) > 24 && flip(Math.sign(dy))) { e.preventDefault(); touchY = null; }
  }, {passive: false});
  addEventListener('touchend', () => { touchY = null; }, {passive: true});
  $('.intro-cue').addEventListener('click', e => { e.preventDefault(); flipTo(heroTop()); });
  stageVideo.addEventListener('ended', () => {
    stageVideo.currentTime = 0;
    const onCover = scrollY < 4 && !stageHeld && !flipping && document.visibilityState === 'visible';
    if (onCover) flipTo(heroTop());
    else if (!stageHeld) stageVideo.play().catch(() => {});
  });
  if ('scrollRestoration' in history) history.scrollRestoration = 'manual';
  if (!location.hash) scrollTo(0, 0);

  /* ---------------------------------------------------------------- Scroll-Grow Media Frames */
  const growers = $$('#overview-frame, .player');
  if (growers.length && !reduced) {
    growers.forEach(g => g.classList.add('grow'));
    let gq = false;
    const paintGrow = () => {
      gq = false; const vh = innerHeight;
      growers.forEach(g => {
        const top = g.getBoundingClientRect().top;
        const p = Math.max(0, Math.min(1, (vh - top) / (vh * 0.85)));
        const isOv = g.id === 'overview-frame';
        const s0 = isOv ? 0.94 : 0.92;
        const s1 = 1;
        g.style.transform = `scale(${(s0 + (s1 - s0) * p).toFixed(4)})`;
      });
    };
    addEventListener('scroll', () => { if (!gq) { gq = true; requestAnimationFrame(paintGrow); } }, {passive: true});
    addEventListener('resize', paintGrow);
    paintGrow();
  }

  /* ---------------------------------------------------------------- Method Stage Explorer */
  const mShell = $('#method-stage');
  const mTabs = $('#method-tabs');
  const mVid = $('#method-video');
  const mProg = $('#method-prog');
  const mToggle = $('#method-toggle');
  let mIdx = 0, mInView = false, mPaused = false;
  const mButtons = (C.methodStages || []).map((st, idx) => {
    const b = el('button');
    b.type = 'button';
    b.role = 'tab';
    b.dataset.accent = st.accent;
    b.append(el('i'), document.createTextNode(st.tab));
    b.addEventListener('click', () => { mPaused = false; selectMethod(idx, true); });
    mTabs.append(b);
    return b;
  });
  function syncMethodBtn() {
    mToggle.dataset.state = mVid.paused ? 'paused' : 'playing';
    mToggle.setAttribute('aria-label', mVid.paused ? 'Play stage animation' : 'Pause stage animation');
  }
  function selectMethod(idx, autoplay) {
    mIdx = idx;
    const st = C.methodStages[idx];
    mShell.dataset.accent = st.accent;
    mButtons.forEach((b, k) => { b.classList.toggle('is-active', k === idx); b.setAttribute('aria-selected', String(k === idx)); });
    $('#method-badge').textContent = st.badge;
    $('#method-title').textContent = st.title;
    $('#method-desc').textContent = st.desc;
    const pillsWrap = $('#method-pills');
    pillsWrap.replaceChildren(...st.pills.map(p => {
      const row = el('div', 'stage-pill-row');
      row.append(el('span', '', p.k), el('strong', '', p.v));
      return row;
    }));
    mVid.src = st.video;
    mVid.poster = st.poster;
    mProg.style.transform = 'scaleX(0)';
    if ((autoplay || mInView) && !reduced && !mPaused) mVid.play().catch(() => {});
    syncMethodBtn();
  }
  mVid.addEventListener('timeupdate', () => {
    if (mVid.duration) mProg.style.transform = `scaleX(${mVid.currentTime / mVid.duration})`;
  });
  mVid.addEventListener('play', syncMethodBtn);
  mVid.addEventListener('pause', syncMethodBtn);
  mToggle.addEventListener('click', () => {
    if (mVid.paused) { mPaused = false; mInView = true; mVid.play().catch(() => {}); }
    else { mPaused = true; mVid.pause(); }
  });
  mVid.addEventListener('click', () => mToggle.click());
  if ('IntersectionObserver' in window) {
    new IntersectionObserver(([e]) => {
      mInView = e.isIntersecting;
      if (mInView && !reduced && !mPaused) mVid.play().catch(() => {});
      else mVid.pause();
    }, {threshold: 0.3}).observe(mShell);
  }
  selectMethod(0, false);

  /* ---------------------------------------------------------------- Visual Prompt Steering (4-Task Counterfactual Stage) */
  const sShell = $('#steering-stage');
  if (sShell && C.steeringDemos?.length) {
    const sTabs = $('#steering-tabs');
    const sVid = $('#steering-video');
    const sToggle = $('#steering-toggle');
    let sInView = false, sPaused = false;
    const sButtons = C.steeringDemos.map((st, idx) => {
      const b = el('button');
      b.type = 'button';
      b.role = 'tab';
      b.dataset.accent = st.accent;
      b.append(el('i'), document.createTextNode(st.tab));
      b.addEventListener('click', () => { sPaused = false; selectSteering(idx, true); });
      sTabs.append(b);
      return b;
    });
    function syncSteeringBtn() {
      sToggle.dataset.state = sVid.paused ? 'paused' : 'playing';
      sToggle.setAttribute('aria-label', sVid.paused ? 'Play steering comparison' : 'Pause steering comparison');
    }
    function selectSteering(idx, autoplay) {
      const st = C.steeringDemos[idx];
      sShell.dataset.accent = st.accent;
      sButtons.forEach((b, k) => { b.classList.toggle('is-active', k === idx); b.setAttribute('aria-selected', String(k === idx)); });
      $('#steering-badge').textContent = st.badge;
      $('#steering-title').textContent = st.title;
      $('#steering-desc').textContent = st.desc;
      const pillsWrap = $('#steering-pills');
      pillsWrap.replaceChildren(...st.pills.map(p => {
        const row = el('div', 'stage-pill-row');
        row.append(el('span', '', p.k), el('strong', '', p.v));
        return row;
      }));
      sVid.src = st.video;
      sVid.poster = st.poster;
      if ((autoplay || sInView) && !reduced && !sPaused) sVid.play().catch(() => {});
      syncSteeringBtn();
    }
    sVid.addEventListener('play', syncSteeringBtn);
    sVid.addEventListener('pause', syncSteeringBtn);
    sToggle.addEventListener('click', () => {
      if (sVid.paused) { sPaused = false; sInView = true; sVid.play().catch(() => {}); }
      else { sPaused = true; sVid.pause(); }
    });
    sVid.addEventListener('click', () => sToggle.click());
    if ('IntersectionObserver' in window) {
      new IntersectionObserver(([e]) => {
        sInView = e.isIntersecting;
        if (sInView && !reduced && !sPaused) sVid.play().catch(() => {});
        else sVid.pause();
      }, {threshold: 0.25}).observe(sShell);
    }
    selectSteering(0, false);
  }

  /* ---------------------------------------------------------------- SteerData Composition Bar */
  const sdBar = $('#steerdata-bar'), sdLeg = $('#steerdata-legend');
  (C.steerDataSources || []).forEach(src => {
    const seg = el('div', 'data-seg');
    seg.style.width = `${Math.max(src.hoursPct, 1.4)}%`;
    seg.style.background = src.color;
    seg.title = `${src.name}: ${src.hoursPct}% hours (${src.episodesPct}% episodes)`;
    sdBar.append(seg);

    const item = el('span', 'data-legend-item');
    const dot = el('i'); dot.style.background = src.color;
    item.append(dot, document.createTextNode(src.name + ' '), el('b', '', src.hoursPct + '%'), el('span', '', `(${src.episodesPct}% ep)`));
    sdLeg.append(item);
  });

  /* ---------------------------------------------------------------- Simulation & Ablation Benchmark Cards */
  const benchGrid = $('#bench-grid');
  function buildBarBench(cfg) {
    const card = el('figure', 'bench');
    const head = el('figcaption', 'bench-head');
    const td = el('div'); td.append(el('h3', '', cfg.title), el('span', '', cfg.note));
    const sc = el('div', 'bench-score');
    const num = el('strong', '', cfg.headline); num.append(el('i', '', cfg.unit || '%'));
    sc.append(num);
    head.append(td, sc);
    card.append(head, el('p', 'bench-delta', cfg.delta));

    const plot = el('div', 'bench-plot');
    const axis = el('div', 'bench-axis');
    [0, 25, 50, 75, 100].forEach(t => { const g = el('span', '', String(t)); g.style.bottom = t + '%'; axis.append(g); });
    const bars = el('div', 'bench-bars');
    cfg.bars.forEach((b, i) => {
      const col = el('div', 'bcol' + (b.tone === 'ours' ? ' is-ours' : b.tone === 'cyan' ? ' is-cyan' : b.tone === 'muted' ? ' is-muted' : ''));
      const bar = el('div', 'bbar');
      bar.style.setProperty('--v', b.value + '%');
      bar.style.transitionDelay = (i * 80) + 'ms';
      bar.append(el('span', 'bval', b.value.toFixed(b.value % 1 ? 1 : 0) + '%'));
      col.append(bar, el('span', 'bname', b.name));
      bars.append(col);
    });
    plot.append(axis, bars);
    card.append(plot);

    if (cfg.splits) {
      const sp = el('div', 'split-pills');
      cfg.splits.forEach(s => {
        const box = el('div', 'split-pill');
        const top = el('div', 'split-pill-top');
        top.append(el('span', '', s.label), el('em', '', s.gain));
        box.append(top, el('strong', '', `${s.s1.toFixed(1)}% → ${s.s2.toFixed(1)}%`));
        sp.append(box);
      });
      card.append(sp);
    }
    return card;
  }

  function buildSpotlightBench(cfg) {
    const card = el('figure', 'bench');
    const head = el('figcaption', 'bench-head');
    const td = el('div'); td.append(el('h3', '', cfg.title), el('span', '', cfg.note));
    const sc = el('div', 'bench-score');
    const num = el('strong', '', cfg.headline); num.append(el('i', '', cfg.unit || ''));
    sc.append(num);
    head.append(td, sc);
    card.append(head, el('p', 'bench-delta', cfg.delta));

    const wrap = el('div', 'hbars');
    cfg.metrics.forEach((m, i) => {
      const row = el('div', 'hbar-row');
      const rh = el('div', 'hbar-row-head');
      rh.append(el('span', '', m.label), el('strong', '', m.value.toFixed(2) + m.suffix));
      const tr = el('div', 'hbar-track');
      const fill = el('div', 'hbar-fill ' + m.tone);
      fill.style.setProperty('--w', Math.min(100, (m.value / m.max) * 100).toFixed(1) + '%');
      fill.style.transitionDelay = (i * 90) + 'ms';
      tr.append(fill);
      row.append(rh, tr);
      wrap.append(row);
    });
    card.append(wrap);
    return card;
  }

  benchGrid.append(
    buildBarBench(C.simBenchmarks.robotwinOverall),
    buildSpotlightBench(C.simBenchmarks.robodojoSpotlight),
    buildBarBench(C.simBenchmarks.guidanceAblation)
  );
  if ('IntersectionObserver' in window) {
    const io = new IntersectionObserver(entries => entries.forEach(e => {
      if (e.isIntersecting) { e.target.classList.add('is-in'); io.unobserve(e.target); }
    }), {threshold: 0.25});
    $$('.bench').forEach(b => io.observe(b));
  } else $$('.bench').forEach(b => b.classList.add('is-in'));

  /* ---------------------------------------------------------------- Direct VLM vs Steer-S1 Efficiency Card */
  const vlmSwitch = $('#vlm-switch'), vlmMetrics = $('#vlm-metrics'), vlmNote = $('#vlm-note');
  function renderVLM(key) {
    const d = C.vlmComparison[key];
    if (!d) return;
    vlmNote.textContent = d.note;
    $$('#vlm-switch button').forEach(b => {
      const on = b.dataset.vlm === key;
      b.classList.toggle('is-active', on);
      b.setAttribute('aria-pressed', String(on));
    });
    const maxTime = Math.max(d.direct.timeMin, d.steer.timeMin);
    const maxTok = Math.max(d.direct.tokensM, d.steer.tokensM);
    const boxes = [
      {
        title: 'Task Success Rate',
        chip: `+${(d.steer.sr - d.direct.sr).toFixed(0)} pp`,
        chipCls: 'teal',
        rows: [
          {label: 'Direct VLM', val: `${d.direct.sr.toFixed(0)}%`, pct: Math.max(2, d.direct.sr * 2), cls: 'direct'},
          {label: 'Steer-S1', val: `${d.steer.sr.toFixed(0)}%`, pct: Math.min(100, d.steer.sr * 2), cls: 'steer'}
        ]
      },
      {
        title: 'Mean Episode Time',
        chip: `${d.speedup} faster`,
        chipCls: '',
        rows: [
          {label: 'Direct VLM', val: `${d.direct.timeMin.toFixed(0)} min`, pct: 100, cls: 'direct'},
          {label: 'Steer-S1', val: `${d.steer.timeMin.toFixed(1)} min`, pct: Math.max(4, (d.steer.timeMin / maxTime) * 100), cls: 'steer'}
        ]
      },
      {
        title: 'VLM Token Usage',
        chip: `−${d.tokenSave}`,
        chipCls: '',
        rows: [
          {label: 'Direct VLM', val: d.tokensRelative ? '100%' : `${d.direct.tokensM}M`, pct: 100, cls: 'direct'},
          {label: 'Steer-S1', val: d.tokensRelative ? '<4%' : `${d.steer.tokensM}M`, pct: Math.max(3.5, (d.steer.tokensM / maxTok) * 100), cls: 'steer'}
        ]
      }
    ];
    vlmMetrics.replaceChildren(...boxes.map(bx => {
      const box = el('div', 'vm-box');
      const top = el('div', 'vm-box-top');
      top.append(el('span', '', bx.title), el('span', 'vm-chip ' + bx.chipCls, bx.chip));
      const pair = el('div', 'vm-pair');
      bx.rows.forEach(r => {
        const row = el('div', 'vm-row');
        const bg = el('div', 'vm-bar-bg');
        const fill = el('div', 'vm-bar-fill ' + r.cls);
        fill.style.width = `${r.pct.toFixed(1)}%`;
        bg.append(fill);
        row.append(el('span', '', r.label), bg, el('strong', '', r.val));
        pair.append(row);
      });
      box.append(top, pair);
      return box;
    }));
  }
  vlmSwitch.addEventListener('click', e => {
    const b = e.target.closest('button[data-vlm]');
    if (b) renderVLM(b.dataset.vlm);
  });
  renderVLM('terra');

  /* ---------------------------------------------------------------- Real-World Rollout Player */
  const rwVideo = $('#player-video'), side = $('#rw-side'), rwToggle = $('#player-toggle');
  const groups = C.conditionGroups, rollouts = C.rollouts;
  let current = -1, activeGroup = '', rwInView = false, rwPaused = false;
  const plusSVG = '<svg viewBox="0 0 10 10" aria-hidden="true"><path d="M5 1v8M1 5h8"/></svg>';
  const plItems = [];

  const chips = groups.map(g => {
    const chip = el('div', 'rw-chip');
    chip.dataset.group = g.key;
    chip.dataset.tone = g.tone || 'teal';
    const head = el('button', 'rw-chip-head');
    head.type = 'button';
    head.setAttribute('aria-expanded', 'false');
    const ic = el('span', 'rw-ic'); ic.innerHTML = plusSVG;
    head.append(ic, el('span', '', g.name));
    head.addEventListener('click', () => {
      if (activeGroup !== g.key) {
        rwPaused = false;
        selectRollout(rollouts.findIndex(r => r.group === g.key), true);
      }
    });
    const body = el('div', 'rw-chip-body');
    body.append(el('p', 'rw-chip-desc', g.desc));
    const list = el('div', 'rw-clips');
    rollouts.forEach((r, i) => {
      if (r.group !== g.key) return;
      const item = el('button', 'pl-item');
      item.type = 'button';
      const thumb = el('span', 'pl-thumb');
      const img = el('img');
      img.src = r.src.replace(/\.mp4(\?.*)?$/, '.webp$1');
      img.alt = ''; img.loading = 'lazy';
      thumb.append(img, el('i', 'pl-progress'));
      const text = el('span', 'pl-text');
      text.append(el('strong', '', r.task), el('span', 'pl-cond', r.condition));
      item.append(thumb, text);
      item.addEventListener('click', () => { rwPaused = false; selectRollout(i, true); });
      list.append(item);
      plItems[i] = item;
    });
    body.append(list);
    chip.append(head, body);
    side.append(chip);
    return chip;
  });

  function syncRW() {
    rwToggle.dataset.state = rwVideo.paused ? 'paused' : 'playing';
    rwToggle.setAttribute('aria-label', rwVideo.paused ? 'Play video' : 'Pause video');
  }
  function playRW() {
    if (!reduced && rwInView && !rwPaused) rwVideo.play().catch(() => {});
    syncRW();
  }
  function selectRollout(i, focus) {
    current = i;
    const r = rollouts[i];
    if (r.group !== activeGroup) {
      activeGroup = r.group;
      chips.forEach(c => {
        const on = c.dataset.group === activeGroup;
        c.classList.toggle('is-open', on);
        c.querySelector('.rw-chip-head').setAttribute('aria-expanded', String(on));
      });
    }
    plItems.forEach((item, k) => {
      item.classList.toggle('is-active', k === i);
      item.setAttribute('aria-current', k === i ? 'true' : 'false');
      if (k !== i) item.querySelector('.pl-progress').style.transform = 'scaleX(0)';
    });
    rwVideo.loop = false;
    rwVideo.src = r.src;
    rwVideo.poster = r.src.replace(/\.mp4(\?.*)?$/, '.webp$1');
    $('#player-title').textContent = r.task;
    $('#player-kicker').textContent = r.condition;
    const badge = $('#player-badge');
    badge.textContent = r.badge || '';
    badge.hidden = !r.badge;
    $('#player-desc').textContent = r.desc || '';
    $('#player-desc').hidden = !r.desc;
    if (focus || rwInView) playRW(); else syncRW();
  }
  rwVideo.addEventListener('ended', () => selectRollout((current + 1) % plItems.length, false));
  rwVideo.addEventListener('timeupdate', () => {
    const p = plItems[current]?.querySelector('.pl-progress');
    if (p && rwVideo.duration) p.style.transform = `scaleX(${rwVideo.currentTime / rwVideo.duration})`;
  });
  rwVideo.addEventListener('play', syncRW);
  rwVideo.addEventListener('pause', syncRW);
  rwToggle.addEventListener('click', () => {
    if (rwVideo.paused) { rwPaused = false; rwInView = true; rwVideo.play().catch(() => {}); }
    else { rwPaused = true; rwVideo.pause(); }
  });
  rwVideo.addEventListener('click', () => rwToggle.click());
  if ('IntersectionObserver' in window) {
    new IntersectionObserver(([e]) => {
      rwInView = e.isIntersecting;
      rwInView ? playRW() : rwVideo.pause();
    }, {threshold: 0.3}).observe(rwVideo);
  }
  selectRollout(C.firstRollout ?? 0, false);

  /* ---------------------------------------------------------------- Real-World Quantitative Chart */
  const rwChart = $('#rw-chart'), rwTabSwitch = $('#rw-tab-switch');
  function renderRWChart(key) {
    const d = C.realWorldCharts[key];
    if (!d) return;
    $$('#rw-tab-switch button').forEach(b => {
      const on = b.dataset.rw === key;
      b.classList.toggle('is-active', on);
      b.setAttribute('aria-pressed', String(on));
    });
    $('#rw-chart-title').textContent = d.title;
    $('#rw-chart-desc').textContent = d.desc;
    $('#rw-footnote').textContent = d.footnote;
    $('#rw-deltas').replaceChildren(...d.deltas.map(dt => {
      const box = el('div');
      box.append(el('b', '', dt.val), el('span', '', dt.label));
      return box;
    }));

    rwChart.classList.remove('is-in');
    rwChart.innerHTML = '';
    const legend = el('div', 'rw-legend');
    d.methods.forEach(m => {
      const s = el('span');
      s.append(el('i', 'tone-' + m.tone), document.createTextNode(m.name));
      legend.append(s);
    });
    const plot = el('div', 'rw-plot');
    const grid = el('div', 'rw-grid');
    [0, 25, 50, 75, 100].forEach(t => { const g = el('span', '', String(t)); g.style.bottom = t + '%'; grid.append(g); });
    plot.append(grid);
    d.tasks.forEach((task, ti) => {
      const grp = el('div', 'rw-group');
      const bars = el('div', 'rw-bars');
      d.methods.forEach(m => {
        const val = m.values[ti];
        const b = el('div', 'rw-bar tone-' + m.tone);
        b.style.setProperty('--v', Math.max(val, 2) + '%');
        b.append(el('span', '', val.toFixed(val % 1 ? 1 : 0)));
        bars.append(b);
      });
      grp.append(bars, el('span', 'rw-cond', task));
      plot.append(grp);
    });
    rwChart.append(legend, plot, el('span', 'rw-axis', d.axis));
    requestAnimationFrame(() => requestAnimationFrame(() => rwChart.classList.add('is-in')));
  }
  rwTabSwitch.addEventListener('click', e => {
    const b = e.target.closest('button[data-rw]');
    if (b) renderRWChart(b.dataset.rw);
  });
  renderRWChart('manipulation');

  /* ---------------------------------------------------------------- Interactive Scaling Law SVG */
  const scaleHost = $('#scaling-chart');
  (function buildScalingChart() {
    const sl = C.scalingLaw;
    const W = 980, H = 310, L = 86, R = 936, T = 36, B = 252;
    const xOf = h => L + (R - L) * (Math.log(h / sl.hours[0]) / Math.log(sl.hours[sl.hours.length - 1] / sl.hours[0]));
    const yOf = v => B - (B - T) * (v / 90);
    const xs = sl.hours.map(xOf);
    const ysS = sl.steerable.map(yOf);
    const ysV = sl.vanilla.map(yOf);

    const ns = 'http://www.w3.org/2000/svg';
    const svg = document.createElementNS(ns, 'svg');
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    svg.setAttribute('role', 'img');
    svg.setAttribute('aria-label', 'Pretraining scaling law: Steerable pretraining rises from 25% to 80% vs Vanilla WAM from 28% to 39%');

    const mk = (tag, attrs) => {
      const n = document.createElementNS(ns, tag);
      Object.entries(attrs || {}).forEach(([k, v]) => n.setAttribute(k, String(v)));
      return n;
    };

    const defs = mk('defs');
    const grad = mk('linearGradient', {id: 'gapGrad', x1: '0', y1: '0', x2: '1', y2: '0'});
    grad.append(
      mk('stop', {offset: '0%', 'stop-color': '#2DD4BF', 'stop-opacity': '0.08'}),
      mk('stop', {offset: '100%', 'stop-color': '#2DD4BF', 'stop-opacity': '0.26'})
    );
    defs.append(grad);
    svg.append(defs);

    // Gridlines
    [0, 20, 40, 60, 80].forEach(tick => {
      const y = yOf(tick);
      svg.append(mk('line', {x1: L, y1: y, x2: R, y2: y, stroke: 'rgba(148,163,184,0.14)', 'stroke-width': 1}));
      const t = mk('text', {x: L - 14, y: y + 4, 'text-anchor': 'end', fill: '#64748b', 'font-size': 12, 'font-family': 'JetBrains Mono, monospace'});
      t.textContent = tick + '%';
      svg.append(t);
    });

    // Shaded area between curves (from index 1..3 where Steer-S1 > Vanilla)
    const polyPts = [
      ...xs.map((x, i) => `${x.toFixed(1)},${ysS[i].toFixed(1)}`),
      ...xs.slice().reverse().map((x, i) => `${x.toFixed(1)},${ysV[xs.length - 1 - i].toFixed(1)}`)
    ].join(' ');
    svg.append(mk('polygon', {points: polyPts, fill: 'url(#gapGrad)'}));

    // Vanilla WAM dashed polyline
    svg.append(mk('polyline', {
      points: xs.map((x, i) => `${x.toFixed(1)},${ysV[i].toFixed(1)}`).join(' '),
      fill: 'none', stroke: '#64748b', 'stroke-width': 2.6, 'stroke-dasharray': '8 6'
    }));

    // Steer-S1 solid polyline
    svg.append(mk('polyline', {
      points: xs.map((x, i) => `${x.toFixed(1)},${ysS[i].toFixed(1)}`).join(' '),
      fill: 'none', stroke: '#2DD4BF', 'stroke-width': 3.5, 'stroke-linecap': 'round', 'stroke-linejoin': 'round'
    }));

    // Interactive column highlights & nodes
    const setReadout = idx => {
      const hLbl = sl.labels[idx], sV = sl.steerable[idx], vV = sl.vanilla[idx], diff = sV - vV;
      $('#scale-readout .sr-hours').textContent = `${hLbl} pretraining`;
      $('#scale-readout .sr-gap').textContent = (diff >= 0 ? `+${diff}` : `${diff}`) + ' pp gap';
      $('#scale-readout .sr-detail').textContent = `Steer-S1 ${sV}% vs Vanilla ${vV}%`;
    };

    xs.forEach((x, i) => {
      svg.append(mk('line', {x1: x, y1: T, x2: x, y2: B, stroke: 'rgba(148,163,184,0.09)', 'stroke-width': 1}));

      // X-axis label
      const xl = mk('text', {x, y: B + 26, 'text-anchor': 'middle', fill: '#cbd5e1', 'font-size': 13, 'font-weight': 600, 'font-family': 'JetBrains Mono, monospace'});
      xl.textContent = sl.labels[i];
      svg.append(xl);

      // Vanilla node + label
      const cv = mk('circle', {cx: x, cy: ysV[i], r: 6, fill: '#090b12', stroke: '#94a3b8', 'stroke-width': 2.5, class: 'svg-point'});
      const lv = mk('text', {x, y: ysV[i] + (i === 0 ? -14 : 22), 'text-anchor': 'middle', fill: '#94a3b8', 'font-size': 12.5, 'font-weight': 600, 'font-family': 'JetBrains Mono, monospace'});
      lv.textContent = sl.vanilla[i] + '%';

      // Steer-S1 node + label
      const cs = mk('circle', {cx: x, cy: ysS[i], r: 7.5, fill: '#2DD4BF', stroke: '#090b12', 'stroke-width': 2.5, class: 'svg-point'});
      const ls = mk('text', {x, y: ysS[i] + (i === 0 ? 24 : -15), 'text-anchor': 'middle', fill: '#2DD4BF', 'font-size': 14, 'font-weight': 700, 'font-family': 'JetBrains Mono, monospace'});
      ls.textContent = sl.steerable[i] + '%';

      [cv, cs].forEach(c => {
        c.addEventListener('mouseenter', () => setReadout(i));
        c.addEventListener('click', () => setReadout(i));
      });
      svg.append(cv, lv, cs, ls);
    });

    // Legend
    const lg = mk('g', {transform: `translate(${L + 8}, 16)`});
    lg.append(mk('circle', {cx: 0, cy: 0, r: 5, fill: '#2DD4BF'}));
    const lt1 = mk('text', {x: 12, y: 4, fill: '#f4f7fc', 'font-size': 12.5, 'font-weight': 600});
    lt1.textContent = 'Steerable Pretraining (Steer-S1 · +55 pp)';
    lg.append(lt1);
    lg.append(mk('circle', {cx: 318, cy: 0, r: 5, fill: '#090b12', stroke: '#94a3b8', 'stroke-width': 2}));
    const lt2 = mk('text', {x: 330, y: 4, fill: '#94a3b8', 'font-size': 12.5});
    lt2.textContent = 'Vanilla WAM Pretraining (+11 pp)';
    lg.append(lt2);
    svg.append(lg);

    // Axis title
    const axT = mk('text', {x: (L + R) / 2, y: H - 8, 'text-anchor': 'middle', fill: '#64748b', 'font-size': 12});
    axT.textContent = 'Cumulative Pretraining Data (hours, log scale)';
    svg.append(axT);

    scaleHost.append(svg);
    setReadout(3);
  })();

  /* ---------------------------------------------------------------- GPM Attention Heatmap Slider Lens */
  const lensEl = $('#gpm-lens'), lensRange = $('#lens-range'), lensStage = lensEl.querySelector('.lens-stage');
  const setSplit = v => {
    const c = Math.max(0.03, Math.min(0.97, v));
    lensEl.style.setProperty('--split', c.toFixed(4));
    lensRange.value = (c * 100).toFixed(1);
  };
  const splitFromEvent = e => {
    const r = lensStage.getBoundingClientRect();
    setSplit((e.clientX - r.left) / r.width);
  };
  let lensTouched = false;
  lensStage.addEventListener('pointerdown', e => {
    lensTouched = true;
    lensStage.setPointerCapture(e.pointerId);
    lensStage.classList.add('is-dragging');
    splitFromEvent(e);
  });
  lensStage.addEventListener('pointermove', e => { if (lensStage.hasPointerCapture(e.pointerId)) splitFromEvent(e); });
  lensStage.addEventListener('pointerup', () => lensStage.classList.remove('is-dragging'));
  lensRange.addEventListener('input', () => { lensTouched = true; setSplit(parseFloat(lensRange.value) / 100); });
  setSplit(0.5);

  $('#lens-mode-switch').addEventListener('click', e => {
    const b = e.target.closest('button[data-right]');
    if (!b) return;
    const mode = b.dataset.right;
    $$('#lens-mode-switch button').forEach(btn => {
      const on = btn.dataset.right === mode;
      btn.classList.toggle('is-active', on);
      btn.setAttribute('aria-pressed', String(on));
    });
    $('#lens-over-img').src = mode === 'diff' ? 'assets/images/attn-diff.webp' : 'assets/images/attn-gpm.webp';
    $('#lens-right-tag').textContent = mode === 'diff' ? 'Attention Difference Map' : 'RGB + GPM (80% SR)';
  });

  // Gentle demo sweep on first scroll into view
  if ('IntersectionObserver' in window && !reduced) {
    let swept = false;
    new IntersectionObserver(([e]) => {
      if (e.isIntersecting && !swept && !lensTouched) {
        swept = true;
        const keys = [[0, 0.5], [700, 0.22], [1700, 0.78], [2400, 0.5]], t0 = performance.now();
        const step = now => {
          if (lensTouched) return;
          const t = now - t0;
          const i = keys.findIndex(kf => kf[0] > t);
          if (i < 0) { setSplit(0.5); return; }
          const [ta, va] = keys[i - 1], [tb, vb] = keys[i], q = (t - ta) / (tb - ta);
          const ease = q < 0.5 ? 4 * q * q * q : 1 - Math.pow(-2 * q + 2, 3) / 2;
          setSplit(va + (vb - va) * ease);
          requestAnimationFrame(step);
        };
        requestAnimationFrame(step);
      }
    }, {threshold: 0.45}).observe(lensEl);
  }

  /* ---------------------------------------------------------------- GPM Quantitative Dumbbell Chart */
  const gpmHost = $('#gpm-chart');
  function renderGPMChart(mode) {
    $$('#gpm-metric-switch button').forEach(b => {
      const on = b.dataset.gpm === mode;
      b.classList.toggle('is-active', on);
      b.setAttribute('aria-pressed', String(on));
    });
    const isAttn = mode === 'attn';
    $('#gpm-metric-title').textContent = isAttn ? 'Attention Lift on Guidance' : 'Trajectory Following Error (px)';
    $('#gpm-metric-desc').textContent = isAttn
      ? 'Action-query attention mass on guided image regions with vs. without guidance across 8 tasks (higher is better).'
      : 'Mean 2D image-space error between predicted TCP trajectory and reference trajectory across 6 tasks (lower is better).';

    const d = isAttn ? C.gpmAnalysis.attentionLift : C.gpmAnalysis.trajError;
    const W = 560, H = 315, L = 52, R = 538, T = 36, B = 248;
    const low = isAttn ? 0.99 : 0, high = isAttn ? 1.26 : 13;
    const ticks = isAttn ? [1.00, 1.05, 1.10, 1.15, 1.20, 1.25] : [0, 2, 4, 6, 8, 10, 12];
    const yOf = v => B - ((v - low) / (high - low)) * (B - T);
    const slot = (R - L) / d.tasks.length;

    const ns = 'http://www.w3.org/2000/svg';
    const svg = document.createElementNS(ns, 'svg');
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    const mk = (tag, attrs) => {
      const n = document.createElementNS(ns, tag);
      Object.entries(attrs || {}).forEach(([k, v]) => n.setAttribute(k, String(v)));
      return n;
    };

    ticks.forEach(t => {
      const y = yOf(t);
      svg.append(mk('line', {
        x1: L, y1: y, x2: R, y2: y,
        stroke: t === 1.0 ? 'rgba(148,163,184,0.38)' : 'rgba(148,163,184,0.12)',
        'stroke-dasharray': t === 1.0 ? '5 5' : '',
        'stroke-width': 1
      }));
      const lbl = mk('text', {x: L - 10, y: y + 4, 'text-anchor': 'end', fill: '#64748b', 'font-size': 11, 'font-family': 'JetBrains Mono, monospace'});
      lbl.textContent = isAttn ? t.toFixed(2) : String(t);
      svg.append(lbl);
    });

    d.tasks.forEach((task, i) => {
      const x = L + slot * (i + 0.5);
      const yR = yOf(d.raw[i]), yG = yOf(d.gpm[i]);

      // Dumbbell connector
      svg.append(mk('line', {x1: x, y1: yR, x2: x, y2: yG, stroke: 'rgba(45,212,191,0.45)', 'stroke-width': 5, 'stroke-linecap': 'round'}));
      // Raw RGB dot
      svg.append(mk('circle', {cx: x, cy: yR, r: 5.5, fill: '#090b12', stroke: '#94a3b8', 'stroke-width': 2.2}));
      // GPM dot
      svg.append(mk('circle', {cx: x, cy: yG, r: 6.2, fill: '#2DD4BF', stroke: '#090b12', 'stroke-width': 2}));

      // Value labels
      const gTxt = mk('text', {x, y: isAttn ? yG - 11 : yG + 17, 'text-anchor': 'middle', fill: '#2DD4BF', 'font-size': 10.5, 'font-weight': 700, 'font-family': 'JetBrains Mono, monospace'});
      gTxt.textContent = isAttn ? d.gpm[i].toFixed(2) : d.gpm[i].toFixed(1);
      svg.append(gTxt);

      // Multi-line task label
      const parts = task.split(' ');
      const l1 = mk('text', {x, y: B + 18, 'text-anchor': 'middle', fill: '#cbd5e1', 'font-size': 10.5});
      l1.textContent = parts[0];
      svg.append(l1);
      if (parts[1]) {
        const l2 = mk('text', {x, y: B + 32, 'text-anchor': 'middle', fill: '#94a3b8', 'font-size': 10.5});
        l2.textContent = parts.slice(1).join(' ');
        svg.append(l2);
      }
    });

    // Legend
    const lg = mk('g', {transform: `translate(${L}, 15)`});
    lg.append(mk('circle', {cx: 0, cy: 0, r: 4.5, fill: '#2DD4BF'}));
    const t1 = mk('text', {x: 10, y: 4, fill: '#f4f7fc', 'font-size': 11.5, 'font-weight': 600});
    t1.textContent = 'RGB + GPM (Ours)';
    lg.append(t1);
    lg.append(mk('circle', {cx: 148, cy: 0, r: 4.5, fill: '#090b12', stroke: '#94a3b8', 'stroke-width': 2}));
    const t2 = mk('text', {x: 158, y: 4, fill: '#94a3b8', 'font-size': 11.5});
    t2.textContent = 'Raw RGB (w/o GPM)';
    lg.append(t2);
    svg.append(lg);

    gpmHost.replaceChildren(svg);
  }
  $('#gpm-metric-switch').addEventListener('click', e => {
    const b = e.target.closest('button[data-gpm]');
    if (b) renderGPMChart(b.dataset.gpm);
  });
  renderGPMChart('attn');

  /* ---------------------------------------------------------------- BibTeX Copy */
  $('#citation-code').textContent = C.citation;
  $('#copy-citation').addEventListener('click', async () => {
    const btn = $('#copy-citation');
    try {
      await navigator.clipboard.writeText(C.citation);
      btn.textContent = 'Copied ✓';
      $('#copy-status').textContent = 'BibTeX copied to clipboard.';
      setTimeout(() => { btn.textContent = 'Copy BibTeX'; }, 1800);
    } catch {
      const range = document.createRange();
      range.selectNodeContents($('#citation-code'));
      const sel = window.getSelection();
      sel.removeAllRanges(); sel.addRange(range);
      $('#copy-status').textContent = 'Citation selected.';
    }
  });

  /* ---------------------------------------------------------------- Figure Lightbox */
  const imgDialog = $('#image-dialog');
  $$('[data-zoom]').forEach(btn => btn.addEventListener('click', () => {
    $('#dialog-image').src = btn.dataset.zoom;
    $('#dialog-image').alt = btn.querySelector('img')?.alt || 'Expanded research figure';
    imgDialog.showModal();
    document.body.classList.add('no-scroll');
  }));
  imgDialog.querySelector('.dialog-close').addEventListener('click', () => imgDialog.close());
  imgDialog.addEventListener('click', e => { if (e.target === imgDialog) imgDialog.close(); });
  imgDialog.addEventListener('close', () => document.body.classList.remove('no-scroll'));

  /* ---------------------------------------------------------------- Scroll Reveal */
  if ('IntersectionObserver' in window && !reduced) {
    const revNodes = $$('.sec-head, .reveal, .bench-grid > .bench');
    const markVisible = n => n.classList.add('is-visible');
    const rev = new IntersectionObserver(entries => entries.forEach(e => {
      if (e.isIntersecting || e.boundingClientRect.top < window.innerHeight) {
        markVisible(e.target);
        rev.unobserve(e.target);
      }
    }), {threshold: 0.01, rootMargin: '0px 0px 40px 0px'});
    revNodes.forEach((n, idx) => {
      n.classList.add('reveal');
      if (n.classList.contains('bench')) n.style.transitionDelay = (idx % 3) * 80 + 'ms';
      const rect = n.getBoundingClientRect();
      if (rect.top < window.innerHeight * 1.05) markVisible(n);
      else rev.observe(n);
    });
    // Ensure hash-jump / fast-scroll never leaves an element invisible
    const sweepVisible = () => revNodes.forEach(n => {
      if (!n.classList.contains('is-visible') && n.getBoundingClientRect().top < window.innerHeight * 1.05) {
        markVisible(n);
        rev.unobserve(n);
      }
    });
    addEventListener('scroll', sweepVisible, {passive: true});
    addEventListener('hashchange', () => setTimeout(sweepVisible, 120));
    setTimeout(sweepVisible, 400);
  }
})();
