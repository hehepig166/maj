'use strict';

// Shared by the live table and standalone replay. Identical physical copies
// appear as one playable choice and enter the softmax denominator only once.
function renderPolicyScores(container, decision, chosenLabel) {
  const analysis = decision.analysis;
  function append(parent, tag, cls, text = '') {
    const node = document.createElement(tag);
    node.className = cls;
    node.textContent = text;
    parent.append(node);
    return node;
  }
  append(container,'p','policy-note',analysis?.detail || 'No policy scores were recorded.');
  const groups = new Map();
  decision.options.forEach((label,i) => {
    const value = analysis?.values[i] ?? null;
    const key = JSON.stringify([label,value]);
    const row = groups.get(key) ?? {label,value,note:analysis?.notes[i],chosen:false,pick:false,weight:0};
    row.weight += analysis?.probabilities?.[i] ?? 0;
    row.chosen ||= i === decision.chosen;
    row.pick ||= i === analysis?.recommendation;
    if (row.note === 'Equivalent copy') row.note = analysis?.notes[i];
    groups.set(key,row);
  });
  const rows = [...groups.values()];
  const direction = analysis?.metric === 'Shanten' ? -1 : 1;
  const scored = rows.filter(r=>r.value !== null);
  const peak = Math.max(...scored.map(r=>direction*r.value));
  let total = 0;
  for (const r of rows) {
    if (!analysis?.probabilities) r.weight = r.value === null ? 0 : Math.exp(direction*r.value - peak);
    total += r.weight;
  }
  rows.sort((a,b)=>b.weight-a.weight || Number(b.pick)-Number(a.pick) || Number(b.chosen)-Number(a.chosen));
  if (analysis?.probabilities) {
    const entropy = -rows.reduce((sum,r)=>sum+(r.weight>0 ? r.weight*Math.log(r.weight) : 0),0);
    append(container,'p','policy-metric','Training distribution · T '+Number(analysis.temperature.toFixed(3))+
      ' · '+Math.exp(entropy).toFixed(2)+' effective choices');
  } else if (scored.length) append(container,'p','policy-metric','Softmax share · '+analysis.metric);
  for (const r of rows) {
    const percent = total ? 100*r.weight/total : 0;
    const line = append(container,'div','policy-row'+(r.chosen || r.pick ? ' policy-selected' : ''));
    const title = append(line,'div','policy-action',r.label);
    const tags = [];
    if (r.chosen) tags.push(chosenLabel);
    if (r.pick) tags.push('AI pick');
    if (tags.length) append(title,'small','policy-badge',tags.join(' · '));
    const bar = append(line,'span','policy-bar');
    bar.setAttribute('aria-hidden','true');
    append(bar,'i','policy-fill').style.width = percent+'%';
    const label = percent > 0 && percent < 0.1 ? '<0.1' : Number(percent.toFixed(1)).toString();
    const number = append(line,'span','policy-number',label+'%');
    if (r.value !== null) number.title = analysis.metric+' '+r.value;
    if (r.note) append(line,'small','policy-reason',r.note);
  }
}
