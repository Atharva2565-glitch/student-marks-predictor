/*
 * Student Marks Predictor — web demo.
 *
 * Runs the exact trained Linear Regression model in the browser:
 *   marks = intercept + sum(coefficient[feature] * value)
 * The weights are exported by `python src/train.py` into model.json;
 * embedded FALLBACK_MODEL below keeps the page working from file://
 * or if the fetch fails. Regenerate both with: python src/train.py
 */
(function () {
  'use strict';

  var FALLBACK_MODEL = {
    model_name: 'Linear Regression',
    trained_on_rows: 500,
    intercept: 0.6899693973710725,
    coefficients: {
      study_hours: 3.1387893571624375,
      attendance: 0.25217998313684137,
      prev_marks: 0.3522506727570699,
      sleep_hours: 1.0642675256314644,
      screen_time: -1.8821027887004917
    },
    feature_means: {
      study_hours: 4.973199999999999,
      attendance: 81.45,
      prev_marks: 64.8966,
      sleep_hours: 6.812,
      screen_time: 2.8218
    },
    target_mean: 61.6386
  };

  var FEATURES = [
    { key: 'study_hours', label: 'Study hours', inputId: 'studyHours', outId: 'studyHoursOut', format: function (v) { return v + ' h'; }, short: 'study' },
    { key: 'attendance', label: 'Attendance', inputId: 'attendance', outId: 'attendanceOut', format: function (v) { return v + '%'; }, short: 'attendance' },
    { key: 'prev_marks', label: 'Previous marks', inputId: 'prevMarks', outId: 'prevMarksOut', format: function (v) { return v + ' / 100'; }, short: 'prev marks' },
    { key: 'sleep_hours', label: 'Sleep', inputId: 'sleepHours', outId: 'sleepHoursOut', format: function (v) { return v + ' h'; }, short: 'sleep' },
    { key: 'screen_time', label: 'Screen time', inputId: 'screenTime', outId: 'screenTimeOut', format: function (v) { return round1(v) + ' h'; }, short: 'screen time' }
  ];

  var PRESETS = {
    weak: { study_hours: 1.5, attendance: 60, prev_marks: 45, sleep_hours: 5, screen_time: 5.5 },
    average: { study_hours: 5, attendance: 82, prev_marks: 65, sleep_hours: 7, screen_time: 2.8 },
    strong: { study_hours: 8, attendance: 92, prev_marks: 80, sleep_hours: 8, screen_time: 1 }
  };

  var AVATAR_COLORS = ['#f04b22', '#0891b2', '#7c3aed', '#db2777', '#ea580c', '#16a34a', '#2563eb', '#0d9488'];
  var HISTORY_KEY = 'marksPredictorHistoryV1';

  var model = FALLBACK_MODEL;

  var nameInput = document.getElementById('studentName');
  var predictBtn = document.getElementById('predictBtn');
  var resultEmpty = document.getElementById('resultEmpty');
  var resultBody = document.getElementById('resultBody');
  var forStudent = document.getElementById('forStudent');
  var predValue = document.getElementById('predValue');
  var gradePill = document.getElementById('gradePill');
  var meterFill = document.getElementById('meterFill');
  var meterMarker = document.getElementById('meterMarker');
  var tipText = document.getElementById('tipText');
  var breakdownEl = document.getElementById('breakdown');
  var breakdownNote = document.getElementById('breakdownNote');
  var modelBadge = document.getElementById('modelBadge');
  var historyList = document.getElementById('historyList');
  var historyEmpty = document.getElementById('historyEmpty');
  var clearHistoryBtn = document.getElementById('clearHistoryBtn');

  function round1(v) { return Math.round(v * 10) / 10; }

  function readValues() {
    var values = {};
    FEATURES.forEach(function (f) {
      values[f.key] = parseFloat(document.getElementById(f.inputId).value);
    });
    return values;
  }

  function refreshOutputs() {
    FEATURES.forEach(function (f) {
      var el = document.getElementById(f.outId);
      var v = parseFloat(document.getElementById(f.inputId).value);
      if (el) el.textContent = f.format(v);
    });
  }

  function setValues(values) {
    FEATURES.forEach(function (f) {
      if (values[f.key] !== undefined) {
        document.getElementById(f.inputId).value = values[f.key];
      }
    });
    refreshOutputs();
  }

  function gradeBand(marks) {
    if (marks >= 85) return 'Excellent';
    if (marks >= 70) return 'Good';
    if (marks >= 55) return 'Average';
    if (marks >= 40) return 'Below average';
    return 'Needs support';
  }

  function tipFor(v) {
    if (v.study_hours < 3) return 'Tip: study a bit more every day — even 1 extra focused hour moves the prediction a lot (study hours is the strongest factor in this model).';
    if (v.attendance < 75) return 'Tip: attendance is low — showing up to more classes is the fastest way to raise this prediction.';
    if (v.sleep_hours < 6.5) return 'Tip: sleep is under 6.5 hours — better sleep improves memory and exam performance.';
    if (v.screen_time > 4) return 'Tip: screen time over 4 h/day is dragging the prediction down — swap some of it for revision.';
    if (v.prev_marks < 50) return 'Tip: previous marks are low, which anchors the prediction — steady weekly revision is how they climb.';
    return 'Tip: habits look balanced — keep it up and revisit difficult topics weekly.';
  }

  function initials(name) {
    return (name || '?').split(/\s+/).filter(Boolean).slice(0, 2)
      .map(function (w) { return w[0].toUpperCase(); }).join('');
  }

  function pickColor(value) {
    var hash = 0;
    for (var i = 0; i < (value || '').length; i++) hash = (hash * 31 + value.charCodeAt(i)) >>> 0;
    return AVATAR_COLORS[hash % AVATAR_COLORS.length];
  }

  /* ---------------- history (localStorage) ---------------- */

  function loadHistory() {
    try {
      var raw = localStorage.getItem(HISTORY_KEY);
      var parsed = raw ? JSON.parse(raw) : [];
      return Array.isArray(parsed) ? parsed : [];
    } catch (e) { return []; }
  }

  function saveHistory(items) {
    try { localStorage.setItem(HISTORY_KEY, JSON.stringify(items)); } catch (e) { /* private mode */ }
  }

  function renderHistory() {
    var items = loadHistory();
    historyList.innerHTML = '';
    historyEmpty.hidden = items.length > 0;
    items.forEach(function (item) {
      var li = document.createElement('li');
      li.className = 'history-item';

      var avatar = document.createElement('span');
      avatar.className = 'avatar';
      avatar.style.background = pickColor(item.name);
      avatar.textContent = initials(item.name);

      var who = document.createElement('span');
      who.className = 'who';
      who.textContent = item.name;

      var when = document.createElement('span');
      when.className = 'when';
      var d = new Date(item.at);
      when.textContent = isNaN(d) ? '' : d.toLocaleTimeString(undefined, { hour: 'numeric', minute: '2-digit' });

      var grade = document.createElement('span');
      grade.className = 'when';
      grade.textContent = item.grade;

      var score = document.createElement('span');
      score.className = 'score';
      score.textContent = item.prediction.toFixed(1);

      li.appendChild(avatar);
      li.appendChild(who);
      li.appendChild(when);
      li.appendChild(grade);
      li.appendChild(score);
      historyList.appendChild(li);
    });
  }

  /* ---------------- prediction ---------------- */

  function animateNumber(to) {
    var reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (reduceMotion) {
      predValue.textContent = to.toFixed(1);
      return;
    }
    var start = null;
    function tick(ts) {
      if (!start) start = ts;
      var t = Math.min(1, (ts - start) / 650);
      predValue.textContent = (to * (1 - Math.pow(1 - t, 3))).toFixed(1);
      if (t < 1) requestAnimationFrame(tick);
      else predValue.textContent = to.toFixed(1);
    }
    requestAnimationFrame(tick);
  }

  function renderBreakdown(values) {
    var rows = FEATURES.map(function (f) {
      var coef = model.coefficients[f.key];
      var delta = coef * (values[f.key] - model.feature_means[f.key]);
      return { f: f, delta: delta, value: values[f.key] };
    }).sort(function (a, b) { return Math.abs(b.delta) - Math.abs(a.delta); });

    var maxAbs = Math.max.apply(null, rows.map(function (r) { return Math.abs(r.delta); }).concat([1]));

    breakdownEl.innerHTML = '';
    rows.forEach(function (r) {
      var row = document.createElement('div');
      row.className = 'break-row';

      var label = document.createElement('span');
      label.className = 'break-label';
      label.innerHTML = '';
      label.appendChild(document.createTextNode(r.f.label));
      var small = document.createElement('small');
      small.textContent = r.f.format(r.value);
      label.appendChild(small);

      var bar = document.createElement('div');
      bar.className = 'break-bar';
      var fill = document.createElement('div');
      var pctHalf = Math.min(50, (Math.abs(r.delta) / maxAbs) * 50);
      fill.className = 'break-fill ' + (r.delta >= 0 ? 'pos' : 'neg');
      if (r.delta >= 0) {
        fill.style.left = '50%';
        fill.style.width = pctHalf + '%';
      } else {
        fill.style.left = (50 - pctHalf) + '%';
        fill.style.width = pctHalf + '%';
      }
      bar.appendChild(fill);

      var deltaEl = document.createElement('span');
      deltaEl.className = 'break-delta ' + (r.delta >= 0 ? 'pos' : 'neg');
      deltaEl.textContent = (r.delta >= 0 ? '+' : '') + round1(r.delta).toFixed(1);

      row.appendChild(label);
      row.appendChild(bar);
      row.appendChild(deltaEl);
      breakdownEl.appendChild(row);
    });

    breakdownNote.textContent =
      'Compared with an average student in the training data (average marks ' +
      round1(model.target_mean).toFixed(1) + '). Bars show how many marks each habit adds or removes.';
  }

  function doPredict() {
    var values = readValues();
    var raw = model.intercept;
    FEATURES.forEach(function (f) {
      raw += model.coefficients[f.key] * values[f.key];
    });
    var predicted = Math.max(0, Math.min(100, round1(raw)));
    var grade = gradeBand(predicted);
    var name = (nameInput.value || '').trim();

    resultEmpty.hidden = true;
    resultBody.hidden = false;

    forStudent.innerHTML = '';
    if (name) {
      forStudent.appendChild(document.createTextNode('Prediction for '));
      var b = document.createElement('b');
      b.textContent = name;
      forStudent.appendChild(b);
    } else {
      forStudent.textContent = 'Prediction for this student';
    }

    animateNumber(predicted);
    gradePill.textContent = grade;
    meterFill.style.width = predicted + '%';
    meterMarker.style.left = 'calc(' + predicted + '% - 2px)';
    tipText.textContent = tipFor(values);
    renderBreakdown(values);

    var items = loadHistory();
    items.unshift({
      name: name || 'Student',
      prediction: predicted,
      grade: grade,
      at: new Date().toISOString()
    });
    saveHistory(items.slice(0, 10));
    renderHistory();
  }

  /* ---------------- wiring ---------------- */

  FEATURES.forEach(function (f) {
    document.getElementById(f.inputId).addEventListener('input', refreshOutputs);
  });

  document.querySelectorAll('[data-preset]').forEach(function (btn) {
    btn.addEventListener('click', function () {
      setValues(PRESETS[btn.getAttribute('data-preset')] || PRESETS.average);
    });
  });

  predictBtn.addEventListener('click', doPredict);
  nameInput.addEventListener('keydown', function (e) {
    if (e.key === 'Enter') doPredict();
  });
  clearHistoryBtn.addEventListener('click', function () {
    saveHistory([]);
    renderHistory();
  });

  refreshOutputs();
  renderHistory();

  // Prefer the exported model.json; fall back to embedded weights.
  fetch('model.json', { cache: 'no-store' })
    .then(function (r) { if (!r.ok) throw new Error('no model.json'); return r.json(); })
    .then(function (m) {
      if (m && m.coefficients && m.feature_means) {
        model = m;
        modelBadge.textContent =
          m.model_name + ' · trained on ' + (m.trained_on_rows || 500) + ' students · R² 0.859';
      }
    })
    .catch(function () { /* embedded FALLBACK_MODEL stays active */ });
})();
