'use strict';
const el = id => document.getElementById(id);
const names = ['You', 'Right AI', 'Across AI', 'Left AI'];
const winds = ['東', '南', '西', '北'];
const handNumbers = ['一', '二', '三', '四'];
const seatWind = (seat,dealer) => winds[(seat-dealer+4)%4];
const honors = ['E', 'S', 'W', 'N', 'P', 'F', 'C'];
const honorNames = [...winds, 'White dragon', 'Green dragon', 'Red dragon'];
const suits = {m: 'characters', p: 'circles', s: 'bamboo'};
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
  return i >= 0 ? honorNames[i] : (t.endsWith('r') ? 'Red ' : '') + t[0] + ' ' + suits[t[1]];
}
function tile(parent, t, button = false) {
  const node = add(parent, button ? 'button' : 'span', '', 'tile');
  const honor = honors.indexOf(t);
  const column = t === 'back' ? 7 : honor >= 0 ? honor : t.endsWith('r') ? 0 : Number(t[0]);
  const row = t === 'back' || honor >= 0 ? 3 : 'mps'.indexOf(t[1]);
  node.style.setProperty('--x', (100 * column / 9) + '%');
  node.style.setProperty('--y', (100 * row / 3) + '%');
  if (t === 'back') node.classList.add('back');
  node.title = pretty(t);
  node.setAttribute('aria-label', node.title);
  if (!button) node.setAttribute('role', 'img');
  return node;
}
const verbs = {dahai:'discarded', pon:'called pon', chi:'called chi', reach:'declared riichi',
  ankan:'declared a concealed kan', kakan:'added a kan', daiminkan:'called kan'};
function moveText(a) { return names[a.actor] + ' ' + verbs[a.kind]; }
function row(parent, left, right) {
  const line = add(parent, 'div', '', 'row');
  add(line, 'span', left); add(line, 'span', right);
}

// Reconstruct visible rivers and melds in order so a called tile leaves its river.
function layout(events) {
  const seats = Array.from({length: 4}, () => ({river: [], melds: [], markNext: false, ready:false}));
  for (const a of events) {
    const seat = seats[a.actor];
    if (a.kind === 'dahai') {
      seat.river.push({...a, sideways:seat.markNext}); seat.markNext = false;
    } else if (a.kind === 'reach') {
      seat.markNext = true; seat.ready = true;
    } else if (a.kind === 'ankan') {
      const exposed = a.consumed.slice().sort((x,y) => Number(x.endsWith('r')) - Number(y.endsWith('r')));
      seat.melds.push({tiles:['back', exposed.at(-1), exposed[1], 'back'], called:-1, kind:a.kind});
    } else if (a.kind === 'kakan') {
      const meld = seat.melds.find(m => m.kind === 'pon' && m.tiles[0][0] === a.tile[0] &&
        m.tiles[0][1] === a.tile[1]);
      if (meld) { meld.extra = a.tile; meld.kind = 'kakan'; }
    } else if (a.consumed && a.target !== undefined) {
      const river = seats[a.target].river;
      const removed = river.pop();
      if (removed?.sideways) seats[a.target].markNext = true;
      const from = (a.target - a.actor + 4) % 4;
      const called = from === 3 ? 0 : from === 2 ? 1 : a.consumed.length;
      const tiles = a.consumed.slice();
      tiles.splice(called, 0, a.tile);
      seat.melds.push({tiles, called, kind:a.kind});
    }
  }
  return seats;
}
function meld(parent, m) {
  const group = add(parent, 'div', '', 'meld');
  group.setAttribute('aria-label', m.kind);
  m.tiles.forEach((t,i) => {
    if (i !== m.called) return tile(group,t);
    const column = add(group, 'span', '', 'called-column');
    // In an added kan the fourth tile sits above the original called tile.
    if (m.extra) tile(add(column, 'span', '', 'sideways'), m.extra);
    tile(add(column, 'span', '', 'sideways'), t);
  });
}
function drawBoard(s, events, watching) {
  const seats = layout(events);
  const latest = events.at(-1);
  for (const id of ['rivers','rails','player-seat','player-rack']) el(id).replaceChildren();
  const legal = new Map(s.actions.flatMap((a,i) => a.hand == null ? [] : [[a.hand,i]]));
  seats.forEach((seat,i) => {
    const river = add(el('rivers'), 'div', '', 'river r'+i);
    river.setAttribute('aria-label', names[i] + ' discards');
    river.style.setProperty('--rows',Math.max(1,Math.ceil(seat.river.length/6)));
    for (const a of seat.river) {
      const n = tile(river, a.tile);
      if (a.sideways) n.classList.add('riichi');
      if (latest?.id === a.id) n.classList.add('last');
    }
    const rail = i === 0 ? el('player-rack') : add(el('rails'), 'div', '', 'rail rail-'+i);
    const label = i === 0 ? el('player-seat') : add(rail, 'div', '', 'seat-meta');
    add(label,'span',seatWind(i,s.dealer)+' · '+names[i]);
    add(label,'span',numbers.format(s.scores[i]),'points');
    if (seat.ready) add(label,'span','Riichi','ready');
    const hand = add(rail, 'div', '', 'concealed');
    if (i === 0) {
      hand.id = 'hand';
      s.hand.forEach(({tile:t,drawn},j) => {
        const n = tile(hand,t,true);
        n.disabled = watching || s.done || !legal.has(j);
        if (drawn) n.classList.add('drawn');
        if (!n.disabled) {
          n.setAttribute('aria-label','Discard '+pretty(t));
          n.onclick = () => post('/move', {action:legal.get(j)});
        }
      });
    } else {
      hand.setAttribute('aria-label', names[i] + ' concealed hand');
      hand.setAttribute('aria-hidden','true');
      for (let k=0; k<13-3*seat.melds.length; k++) tile(hand,'back');
    }
    const zone = add(rail, 'div', '', 'meld-zone');
    zone.setAttribute('aria-label', names[i]+' exposed melds');
    seat.melds.forEach(m => meld(zone, m));
  });
}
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
  el('win-round').textContent = el('round').textContent+' · '+s.honba+'本場';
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
  Array.from(el('hand').children).forEach((button,i) => {
    const match = remaining.indexOf(hand[i].tile);
    button.classList.toggle('call-tile',match >= 0);
    if (match >= 0) remaining.splice(match,1);
  });
}
function decision(s,events,watching) {
  const last = events.at(-1);
  el('call-tray').hidden = true;
  for (const id of ['actions','call-source','focus','playback-controls']) el(id).replaceChildren();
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
  if (last?.kind === 'dahai' && last.actor !== 0 && choices.has('pass')) {
    const source = el('call-source');
    add(source,'span',names[last.actor]);
    tile(source,last.tile);
    source.setAttribute('aria-label',moveText(last)+' '+pretty(last.tile));
  } else {
    el('call-source').removeAttribute('aria-label');
  }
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
// The in-flow tray reserves room when choices wrap. Lift its buttons into the free
// space between the rivers and the hand, keeping wide rows clear of the side racks.
function centerCalls() {
  const tray = el('call-tray');
  if (tray.hidden) return;
  const actions = el('actions').getBoundingClientRect();
  const rack = el('player-rack').getBoundingClientRect();
  let riverEnd = document.querySelector('.r0').getBoundingClientRect().bottom;
  for (const obstacle of document.querySelectorAll('.felt .river,.felt .rail,.felt .seat-meta,#center')) {
    const box = obstacle.getBoundingClientRect();
    if (box.left < actions.right && box.right > actions.left) riverEnd = Math.max(riverEnd,box.bottom);
  }
  const top = Math.max(riverEnd + 4,(riverEnd + rack.top - actions.height)/2);
  tray.style.setProperty('--call-offset',Math.min(0,top - tray.getBoundingClientRect().top)+'px');
}
new ResizeObserver(centerCalls).observe(el('table'));
function paint(s,events,watching) {
  playing = watching;
  document.getElementById('policy').textContent = s.policy;
  el('round').textContent = winds[s.wind]+handNumbers[s.number-1]+'局';
  el('seat-wind').textContent = seatWind(0,s.dealer);
  el('remaining').textContent = s.done ? '終局' : '残'+s.tiles_left+'枚';
  el('counters').textContent = s.honba+'本場 · 供託'+s.sticks;
  el('dora').replaceChildren(); s.indicators.forEach(t=>tile(el('dora'),t));
  drawBoard(s,events,watching);
  el('decision').hidden = s.done || !!s.winners; el('final').hidden = !s.done || !!s.winners;
  showWinningHands(s);
  decision(s,events,watching);
  centerCalls();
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
