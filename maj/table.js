'use strict';
const el = id => document.getElementById(id);
const names = ['You', 'Right AI', 'Across AI', 'Left AI'];
const winds = ['東', '南', '西', '北'];
const handNumbers = ['一', '二', '三', '四'];
const seatWind = (seat,dealer) => winds[(seat-dealer+4)%4];
const honors = ['E', 'S', 'W', 'N', 'P', 'F', 'C'];
const honorNames = [...winds, 'White dragon', 'Green dragon', 'Red dragon'];
const numbers = new Intl.NumberFormat('en-US');
let state, busy = false;
let pendingFrames = [], frameStarted = 0, frameTimer;
let playing = false;

function add(parent, tag, text, cls) {
  const node = document.createElement(tag);
  if (text) node.textContent = text;
  if (cls) node.className = cls;
  parent.append(node);
  return node;
}
function pretty(t) {
  if (t === 'back') return 'Concealed tile';
  const i = honors.indexOf(t);
  return i >= 0 ? honorNames[i] : t;
}
function tile(parent, t) {
  const node = add(parent, 'span', '', 'tile');
  const honor = honors.indexOf(t);
  const column = t === 'back' ? 7 : honor >= 0 ? honor : t.endsWith('r') ? 0 : Number(t[0]);
  const row = t === 'back' || honor >= 0 ? 3 : 'mps'.indexOf(t[1]);
  node.style.setProperty('--x', (100 * column / 9) + '%');
  node.style.setProperty('--y', (100 * row / 3) + '%');
  if (t === 'back') node.classList.add('back');
  node.title = pretty(t);
  node.setAttribute('aria-label', node.title);
  node.setAttribute('role', 'img');
  return node;
}
const verbs = {dahai:'discarded', pon:'called pon', chi:'called chi', reach:'declared riichi',
  ankan:'declared a concealed kan', kakan:'added a kan', daiminkan:'called kan'};
function moveText(a) { return names[a.actor] + ' ' + verbs[a.kind]; }
function row(parent, left, right) {
  const line = add(parent, 'div', '', 'row');
  add(line, 'span', left); add(line, 'span', right);
}

// The same Viewer3D, MJAI state machine and meld renderer power the offline replay.
// The server supplies public calls/discards, hand lengths, and seat zero's tiles.
let boardViewer, boardKey, appliedEvents = 0;
function drawBoard(s, events, watching) {
  const key = s.id+'/'+s.hand_id;
  if (key !== boardKey || events.length < appliedEvents) {
    boardViewer?.destroy();
    boardKey = key;
    appliedEvents = 0;
    boardViewer = RiichiEnv3DViewer.fromElement(el('board'), [{type:'start_game',names}], 0, 0, true);
    boardViewer.setLanguage('ja');
    boardViewer.gameState.appendEvent({
      type:'start_kyoku', bakaze:'ESWN'[s.wind], kyoku:s.number, oya:s.dealer,
      honba:s.honba, kyotaku:s.sticks, scores:s.scores, dora_marker:s.indicators[0]
    });
    boardResize.disconnect();
    boardResize.observe(el('board').querySelector('.viewer-stage'));
    boardResize.observe(el('actions'));
  }
  for (const e of events.slice(appliedEvents)) {
    // An added kan may carry only pai. The viewer also expects a consumed field.
    const consumed = e.consumed ?? (e.kind==='kakan' ? [e.tile] : undefined);
    boardViewer.gameState.appendEvent({type:e.kind, actor:e.actor, target:e.target,
      pai:e.tile, consumed, tsumogiri:e.tsumogiri});
  }
  appliedEvents = events.length;
  const board = boardViewer.gameState.getState();
  const players = board.players.map((p,i)=>({...p,
    hand:i===0 ? s.hand.map(t=>t.tile) : Array(s.hand_sizes[i]).fill('?'),
    score:s.scores[i], riichi:s.riichi[i]
  }));
  const afterKan = ['ankan','daiminkan','kakan'].includes(board.lastEvent?.type) &&
    board.lastEvent.actor === s.draw_actor;
  const lastEvent = s.draw_actor == null || afterKan ? board.lastEvent : {type:'tsumo',actor:s.draw_actor};
  boardViewer.renderer.render({...board,players, lastEvent,
    currentActor:s.draw_actor ?? board.currentActor,
    doraMarkers:s.indicators, wallRemaining:s.tiles_left, kyotaku:s.sticks
  }, undefined, {showOpponentHands:false,showWaits:false});
  const round = el('board').querySelector('.center-display strong');
  round.textContent = roundName(s);
  const ownWind = el('board').querySelector('.center-wind-0');
  ownWind.title = '自風 '+seatWind(0,s.dealer);
  ownWind.setAttribute('aria-label',ownWind.title);
  const last = events.at(-1);
  if (last?.kind === 'dahai') {
    const river = el('board').querySelectorAll('.river-3d')[last.actor];
    const offered = Array.from(river.querySelectorAll('.river-row-3d > div')).at(-1);
    offered?.classList.add('latest-discard');
    if (offered) offered.title = pretty(last.tile);
  }
  el('docked-hand').replaceChildren();
  el('docked-hand').hidden = true;
  const legal = new Map(s.actions.flatMap((a,i)=>a.hand == null ? [] : [[a.hand,i]]));
  for (const [i,node] of el('board').querySelectorAll('.own-tile-3d').entries()) {
    if (s.hand[i].drawn) node.style.marginLeft = '28px';
    const action = legal.get(i);
    const enabled = !watching && !s.done && action !== undefined;
    node.setAttribute('role',enabled ? 'button' : 'img');
    node.setAttribute('aria-label',(enabled ? 'Discard ' : '')+pretty(s.hand[i].tile));
    if (!enabled) continue;
    node.tabIndex = 0;
    node.onclick = ()=>post('/move',{action});
    node.onkeydown = event=>{
      if (event.key==='Enter' || event.key===' ') {
        event.preventDefault();
        if (!event.repeat) node.click();
      }
    };
  }
}
function roundName(s) { return winds[s.wind]+handNumbers[s.number-1]+'局'; }
function button(parent, text, callback, primary = false) {
  const b = add(parent,'button',text,'control'+(primary?' primary':''));
  b.onclick = callback;
  return b;
}
function showWinningHands(s) {
  const review = el('win-review');
  const wasHidden = review.hidden;
  review.hidden = !s.winners?.length;
  if (review.hidden) return;
  el('win-round').textContent = roundName(s)+' · '+s.honba+'本場';
  el('win-title').textContent = s.winners.length===1 ? 'Winning hand' : 'Winning hands';
  const hands = el('winning-hands');
  hands.replaceChildren();
  for (const win of s.winners) {
    const card = add(hands,'section','','winner');
    const heading = add(card,'div','','win-heading');
    add(heading,'strong',seatWind(win.actor,s.dealer)+' · '+names[win.actor]);
    const method = win.actor===win.target ? 'Tsumo' : 'Ron from '+names[win.target];
    add(heading,'span',method+' · +'+numbers.format(win.deltas[win.actor]));
    const tiles = add(card,'div','','win-tiles');
    const closed = add(tiles,'div','','win-group');
    win.concealed.forEach(t=>tile(closed,t));
    const winning = tile(tiles,win.tile);
    winning.classList.add('winning-tile');
    winning.title = 'Winning tile · '+pretty(win.tile);
    winning.setAttribute('aria-label',winning.title);
    for (const set of win.melds) {
      const group = add(tiles,'div','','win-group win-meld');
      group.setAttribute('role','group');
      group.setAttribute('aria-label','Meld');
      set.forEach(t=>tile(group,t));
    }
  }
  el('next-hand').textContent = s.done ? 'View final standings' : 'Next hand';
  if (wasHidden) el('win-title').focus({preventScroll:true});
}
function highlightTiles(hand,tiles) {
  const remaining = [...tiles];
  Array.from(el('table').querySelectorAll('.own-tile-3d')).forEach((button,i) => {
    const match = remaining.indexOf(hand[i].tile);
    button.classList.toggle('call-tile',match >= 0);
    if (match >= 0) remaining.splice(match,1);
  });
}
function decision(s,events,watching) {
  const last = events.at(-1);
  el('call-tray').hidden = true;
  for (const id of ['actions','focus','playback-controls']) el(id).replaceChildren();
  if (s.done || s.winners) return;
  const cuts = s.actions.some(a=>a.hand !== null);
  el('turn-label').textContent = watching ? 'At the table' : 'Your turn';
  el('prompt').textContent = watching ? 'Opponents are playing' : cuts ? 'Choose a discard' : 'Respond to the table';
  if (last) {
    if (last.tile) tile(el('focus'),last.tile);
    add(el('focus'),'span',moveText(last)+(last.tile?' · '+pretty(last.tile):''));
  } else {
    add(el('focus'),'span','Tap a tile to discard.');
  }
  if (watching) {
    button(el('playback-controls'),state?.winners ? 'Skip to result' : 'Skip to my turn',finishPlayback);
    return;
  }
  // Several legal indices may represent the same call using identical physical copies.
  const choices = new Map();
  s.actions.forEach((action,index) => {
    if (action.hand === null && !choices.has(action.label)) choices.set(action.label,{action,index});
  });
  if (!choices.size) return;
  el('call-tray').hidden = false;
  const ordered = [...choices.values()].sort((x,y) => Number(x.action.kind==='pass')-Number(y.action.kind==='pass'));
  for (const {action:a,index} of ordered) {
    const title = ({pass:'Pass',pon:'Pon',chi:'Chi',daiminkan:'Open kan',ankan:'Closed kan',
      kakan:'Added kan',riichi:'Riichi',ron:'Ron',tsumo:'Tsumo',kyushukyuhai:'Abortive draw'})[a.kind] || a.label;
    const b = button(el('actions'),title,()=>post('/move',{action:index}),a.kind==='ron'||a.kind==='tsumo');
    b.classList.toggle('pass',a.kind==='pass');
    b.setAttribute('aria-label',a.label);
    for (const t of a.tiles) tile(b,t);
    if (['chi','pon','daiminkan','ankan'].includes(a.kind)) {
      b.onmouseenter = b.onfocus = () => highlightTiles(s.hand,a.tiles);
      b.onmouseleave = b.onblur = () => highlightTiles(s.hand,[]);
    }
  }
}
// Keep ordinary calls on the felt. When wrapped choices would cover tiles,
// use the space below the scene for the controls and the same rendered rack.
function placeCalls() {
  const tray = el('call-tray'), table = el('table'), dock = el('docked-hand');
  const slot = el('board').querySelector('.own-hand-area-3d');
  if (!slot) return;
  if (dock.firstElementChild) slot.append(dock.firstElementChild);
  dock.hidden = true;
  if (tray.hidden) {
    table.style.removeProperty('--reserve');
    return;
  }
  const buttons = el('actions').getBoundingClientRect();
  // Leave space for a wrapped tray and rack even in a short landscape viewport.
  table.style.setProperty('--reserve', (buttons.height + Math.min(table.clientWidth*.1,65) + 14)+'px');
  let rackTop = slot.getBoundingClientRect().top;
  const occupied = el('board').querySelectorAll('.river-row-3d,.player-panel-3d,.opp-meld-group,.center-info-3d');
  let riverBottom = 0;
  for (const node of occupied) {
    const r = node.getBoundingClientRect();
    if (r.left < buttons.right && r.right > buttons.left) riverBottom = Math.max(riverBottom,r.bottom);
  }
  if (rackTop - riverBottom < buttons.height + 6) {
    dock.append(slot.firstElementChild);
    dock.hidden = false;
    const boardBottom = el('board').getBoundingClientRect().bottom;
    dock.style.paddingTop = Math.max(4,riverBottom + buttons.height + 6 - boardBottom)+'px';
    rackTop = dock.firstElementChild.getBoundingClientRect().top;
  }
  tray.style.top = ((rackTop+riverBottom-buttons.height)/2 - table.getBoundingClientRect().top)+'px';
}
const boardResize = new ResizeObserver(placeCalls);
let displayedState, policyRequest = 0, studyMatch;
const studyCache = new Map();
async function showPolicy(s) {
  const request = ++policyRequest;
  if (studyMatch !== s.id) {studyCache.clear();studyMatch=s.id;}
  const recent = (s.recent_policy || []).slice().reverse();
  const reveal = el('study-tiles').checked;
  const missing = recent.filter(d=>!studyCache.has(d.event));
  const box = el('policy-choices');
  const expanded = new Set([...box.querySelectorAll('details[data-event][open]')].map(node=>node.dataset.event));
  box.replaceChildren();
  if (s.hint) {
    add(box,'h3','Your turn · '+s.policy,'policy-heading');
    renderPolicyScores(box,s.hint,'AI pick');
  }
  let unavailable = false;
  if (reveal && missing.length) {
    const query = new URLSearchParams({id:s.id});
    for (const d of missing) query.append('event',d.event);
    try {
      const response = await fetch('/policy-choices?'+query);
      if (!response.ok) throw Error();
      const choices = await response.json();
      if (request !== policyRequest) return;
      for (const d of missing) if (choices[d.event]) studyCache.set(d.event,choices[d.event]);
    } catch {
      if (request !== policyRequest) return;
      unavailable = true;
    }
  }
  for (const [i,redacted] of recent.entries()) {
    const d = (reveal && studyCache.get(redacted.event)) || redacted;
    const title = names[d.seat]+' · '+d.options[d.chosen];
    const inline = !s.hint && i===0;
    const section = inline ? box : add(box,'details','','policy-previous');
    if (!inline) {
      section.dataset.event = redacted.event;
      section.open = expanded.has(String(redacted.event));
    }
    add(section,inline?'h3':'summary',title,'policy-heading');
    renderPolicyScores(section,d,'Played');
  }
  if (unavailable) add(box,'p','Could not load alternative tile names. Toggle the checkbox to retry.','policy-note');
  if (!s.hint && !recent.length) add(box,'p','Waiting for a policy decision.','policy-note');
}
function refreshPolicyPanel() {
  if (el('policy-panel').open && displayedState) showPolicy(displayedState);
  else policyRequest++;
}
el('policy-panel').ontoggle = refreshPolicyPanel;
el('study-tiles').onchange = refreshPolicyPanel;
function paint(s,events,watching) {
  playing = watching;
  displayedState = s;
  if (el('policy-panel').open) showPolicy(s);
  document.getElementById('policy').textContent = s.policy;
  drawBoard(s,events,watching);
  el('decision').hidden = s.done || !!s.winners; el('final').hidden = !s.done || !!s.winners;
  showWinningHands(s);
  decision(s,events,watching);
  placeCalls();
  el('history').replaceChildren();
  for (const a of events.slice(-5).reverse()) row(el('history'),moveText(a),a.tile?pretty(a.tile):'');
  if (!events.length) add(el('history'),'small','No discards yet.');
  el('results').replaceChildren();
  for (const r of s.outcomes.slice().reverse()) {
    const outcome = r.kind==='hora' ? names[r.actor]+(r.actor===r.target?' tsumo':' ron') : 'Draw';
    const points=r.deltas[0]; row(el('results'),r.hand+' · '+outcome,(points>=0?'+':'')+numbers.format(points));
  }
  if (!s.outcomes.length) add(el('results'),'small','First hand in progress.');
  if (s.done) {
    el('standings').replaceChildren();
    s.ranks.map((rank,i)=>({rank,i})).sort((a,b)=>a.rank-b.rank).forEach(({rank,i})=>
      row(el('standings'),rank+'. '+names[i],numbers.format(s.scores[i])));
  }
}
function finishPlayback() {
  clearTimeout(frameTimer);
  pendingFrames = [];
  paint(state,state.board_events,false);
}
function scheduleNextFrame() {
  clearTimeout(frameTimer);
  const delay = el('pace').valueAsNumber * 1000;
  if (delay === 0) return finishPlayback();
  const elapsed = performance.now() - frameStarted;
  frameTimer = setTimeout(nextFrame,Math.max(0,delay-elapsed));
}
function nextFrame() {
  if (!pendingFrames.length || el('pace').valueAsNumber === 0) return finishPlayback();
  const frame = pendingFrames.shift();
  paint(frame,frame.board_events,true);
  frameStarted = performance.now();
  scheduleNextFrame();
}
function show({ai_frames = [], ...s}) {
  state = s;
  pendingFrames = ai_frames;
  nextFrame();
}
async function post(url,fields) {
  if(busy || playing) return;
  busy=true; el('error').textContent='';
  try {
    const old=state;
    const res=await fetch(url,{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({id:old.id,revision:old.revision,...fields})});
    const s=await res.json();
    if(!res.ok) throw new Error(s.error || 'Move unavailable');
    show(s);
  } catch(e) {el('error').textContent=e.message+' Reload to resume.';} finally {busy=false;}
}
el('again').onclick=()=>post('/new',{});
el('next-hand').onclick=()=>post('/next',{});
const pace = el('pace');
try {
  // Previous versions stored the preset in milliseconds.
  const saved = localStorage.getItem('maj-table-pace');
  if (saved !== null && /^\d+$/.test(saved) && Number(saved) <= Number(pace.max)*1000) {
    pace.value = Number(saved)/1000;
  }
} catch {}
function displayDelay() {
  const seconds = pace.valueAsNumber;
  el('pace-value').textContent = seconds+' s';
  pace.setAttribute('aria-valuetext',seconds === 0 ? 'Instant' : seconds+(seconds === 1 ? ' second' : ' seconds'));
}
pace.oninput = () => {
  displayDelay();
  try {localStorage.setItem('maj-table-pace',String(Math.round(pace.valueAsNumber*1000)));} catch {}
  if (playing) scheduleNextFrame();
};
displayDelay();
fetch('/state').then(r=>r.json()).then(show).catch(()=>{el('error').textContent='Could not load this table. Reload to resume.'});
