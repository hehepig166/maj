'use strict';

// Used by both the live table and the self-contained replay export.
function renderPolicyScores(container, decision, chosenLabel) {
  const analysis = decision.analysis;
  const append = (parent, tag, cls, text) => {
    const node = document.createElement(tag);
    node.className = cls;
    node.textContent = text ?? '';
    parent.append(node);
    return node;
  };
  if (!analysis) {
    append(container,'p','policy-note','Scores were not recorded for this decision.');
    return;
  }
  append(container,'p','policy-note',analysis.detail);
  const groups = new Map();
  decision.options.forEach((label,i) => {
    const value = analysis.values[i];
    const key = JSON.stringify([label,value]);
    const row = groups.get(key) ?? {label,value,note:analysis.notes[i],chosen:false,pick:false};
    row.chosen ||= i === decision.chosen;
    row.pick ||= i === analysis.recommendation;
    if (row.note === 'Equivalent copy') row.note = analysis.notes[i];
    groups.set(key,row);
  });
  const rows = [...groups.values()];
  const ranked = rows.filter(r=>r.value != null);
  const lower = analysis.metric === 'Shanten';
  ranked.sort((a,b)=>(lower ? a.value-b.value : b.value-a.value) || Number(b.pick)-Number(a.pick) || Number(b.chosen)-Number(a.chosen));
  // Use a common zero baseline for positive and negative values within this decision.
  const low = Math.min(0,...ranked.map(r=>r.value)), high = Math.max(0,...ranked.map(r=>r.value));
  const scale = 100 / (high-low || 1), zero = -low*scale;
  function renderRow(parent,r) {
    const line = append(parent,'div','policy-row'+(r.chosen || r.pick ? ' policy-selected' : ''));
    const title = append(line,'div','policy-action',r.label);
    const tags = [];
    if (r.chosen) tags.push(chosenLabel);
    if (r.pick) tags.push('AI pick');
    if (tags.length) append(title,'small','policy-badge',tags.join(' · '));
    if (r.value != null) {
      const bar = append(line,'span','policy-bar');
      bar.setAttribute('aria-hidden','true');
      bar.style.setProperty('--zero',zero+'%');
      const fill = append(bar,'i','policy-fill');
      fill.style.left = Math.min(zero,zero+r.value*scale)+'%';
      fill.style.width = Math.abs(r.value)*scale+'%';
      const number = append(line,'span','policy-number',Number(r.value.toFixed(4)).toString());
      number.title = String(r.value);
    }
    if (r.note) append(line,'small','policy-reason',r.note);
  }
  if (ranked.length) append(container,'p','policy-metric',analysis.metric+' · '+(lower?'lower':'higher')+' ranks first');
  ranked.forEach(r=>renderRow(container,r));
  const unscored = rows.filter(r=>r.value == null);
  unscored.filter(r=>r.chosen || r.pick).forEach(r=>renderRow(container,r));
  const others = unscored.filter(r=>!r.chosen && !r.pick);
  if (others.length) {
    const detail = append(container,'details','policy-others');
    append(detail,'summary','','Unscored moves ('+others.length+')');
    others.forEach(r=>renderRow(detail,r));
  }
}
