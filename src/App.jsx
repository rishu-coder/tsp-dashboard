import { useState, useEffect, useRef, useCallback } from "react";

// ============================================================
// DATA & CONSTANTS
// ============================================================
const CITIES = ["London","Birmingham","Manchester","Leeds","Liverpool","Bristol","Newcastle","Sheffield","Nottingham","Cardiff"];
const COORDS = {
  London:     { lat: 51.5074, lon: -0.1278 },
  Birmingham: { lat: 52.4862, lon: -1.8904 },
  Manchester: { lat: 53.4808, lon: -2.2426 },
  Leeds:      { lat: 53.8008, lon: -1.5491 },
  Liverpool:  { lat: 53.4084, lon: -2.9916 },
  Bristol:    { lat: 51.4545, lon: -2.5879 },
  Newcastle:  { lat: 54.9783, lon: -1.6178 },
  Sheffield:  { lat: 53.3811, lon: -1.4701 },
  Nottingham: { lat: 52.9548, lon: -1.1581 },
  Cardiff:    { lat: 51.4816, lon: -3.1791 },
};
const CONGESTION = {
  London:1.5,Birmingham:1.2,Manchester:1.2,Leeds:1.1,Liverpool:1.1,
  Bristol:1.1,Newcastle:1.0,Sheffield:1.0,Nottingham:1.0,Cardiff:1.0
};
const TOD_PENALTIES = { morning_peak:1.3, midday:1.0, evening_peak:1.2, night:0.8 };
const CONGESTION_COLORS = {
  London:"#ff4444",Birmingham:"#ff9900",Manchester:"#ff9900",
  Leeds:"#ffdd00",Liverpool:"#ffdd00",Bristol:"#ffdd00",
  Newcastle:"#44cc44",Sheffield:"#44cc44",Nottingham:"#44cc44",Cardiff:"#44cc44"
};

// Map projection helpers (lon/lat → SVG x/y)
const MAP_W = 480, MAP_H = 560;
const LON_MIN = -6.5, LON_MAX = 2.5, LAT_MIN = 49.3, LAT_MAX = 56.5;
function proj(lat, lon) {
  const x = ((lon - LON_MIN) / (LON_MAX - LON_MIN)) * MAP_W;
  const y = ((LAT_MAX - lat) / (LAT_MAX - LAT_MIN)) * MAP_H;
  return { x, y };
}

function haversine(lat1, lon1, lat2, lon2) {
  const R = 6371;
  const dLat = (lat2 - lat1) * Math.PI / 180;
  const dLon = (lon2 - lon1) * Math.PI / 180;
  const a = Math.sin(dLat/2)**2 + Math.cos(lat1*Math.PI/180)*Math.cos(lat2*Math.PI/180)*Math.sin(dLon/2)**2;
  return R * 2 * Math.atan2(Math.sqrt(a), Math.sqrt(1-a));
}

function buildCostMatrix(subset, tod) {
  const n = subset.length;
  const pen = TOD_PENALTIES[tod];
  const mat = Array.from({length:n}, () => Array(n).fill(0));
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
    if (i !== j) {
      const c1 = subset[i], c2 = subset[j];
      const d = haversine(COORDS[c1].lat,COORDS[c1].lon,COORDS[c2].lat,COORDS[c2].lon);
      mat[i][j] = d * ((CONGESTION[c1] + CONGESTION[c2]) / 2) * pen;
    }
  }
  return mat;
}

// Nearest-neighbour heuristic TSP
function solveTSPNN(mat, start=0) {
  const n = mat.length;
  const visited = new Set([start]);
  const route = [start];
  let cur = start, cost = 0;
  while (visited.size < n) {
    let best = Infinity, next = -1;
    for (let j = 0; j < n; j++) {
      if (!visited.has(j) && mat[cur][j] < best) { best = mat[cur][j]; next = j; }
    }
    cost += best; route.push(next); visited.add(next); cur = next;
  }
  cost += mat[cur][start]; route.push(start);
  return { route, cost };
}

// 2-opt improvement
function twoOpt(route, mat) {
  let improved = true;
  let best = route.slice();
  while (improved) {
    improved = false;
    for (let i = 1; i < best.length - 2; i++) {
      for (let j = i + 1; j < best.length - 1; j++) {
        const d1 = mat[best[i-1]][best[i]] + mat[best[j]][best[j+1]];
        const d2 = mat[best[i-1]][best[j]] + mat[best[i]][best[j+1]];
        if (d2 < d1 - 0.001) {
          best = [...best.slice(0,i), ...best.slice(i,j+1).reverse(), ...best.slice(j+1)];
          improved = true;
        }
      }
    }
  }
  let cost = 0;
  for (let k = 0; k < best.length - 1; k++) cost += mat[best[k]][best[k+1]];
  return { route: best, cost };
}

function routeCost(route, mat) {
  let c = 0;
  for (let k = 0; k < route.length - 1; k++) c += mat[route[k]][route[k+1]];
  return c;
}

// Simulated annealing
function solveSimAnneal(mat, iterations=3000) {
  const n = mat.length;
  let cur = [...Array(n).keys()];
  let curCost = routeCost([...cur, cur[0]], mat);
  let best = cur.slice(), bestCost = curCost;
  let T = 500;
  const steps = [];
  for (let i = 0; i < iterations; i++) {
    const a = 1 + Math.floor(Math.random() * (n-1));
    const b = 1 + Math.floor(Math.random() * (n-1));
    const next = cur.slice(); [next[a], next[b]] = [next[b], next[a]];
    const nextCost = routeCost([...next, next[0]], mat);
    const delta = nextCost - curCost;
    if (delta < 0 || Math.random() < Math.exp(-delta / T)) {
      cur = next; curCost = nextCost;
      if (curCost < bestCost) { best = cur.slice(); bestCost = curCost; }
    }
    T *= 0.997;
    if (i % 100 === 0) steps.push({ iter: i, cost: bestCost, T: Math.round(T) });
  }
  return { route: [...best, best[0]], cost: bestCost, steps };
}

// ============================================================
// COLOURS / THEME
// ============================================================
const C = {
  bg: "#0d0e1a",
  panel: "#13152a",
  border: "#252847",
  accent: "#5b8dee",
  accent2: "#00e5c3",
  accent3: "#ff6b6b",
  accent4: "#ffcc44",
  text: "#e2e4f0",
  muted: "#7a7fa8",
  highlight: "#1e2240",
};

const TABS = ["Route Solver", "Algorithm Race", "Cost Heatmap", "SA Convergence", "City Inspector", "AI Explain"];

// ============================================================
// MINI COMPONENTS
// ============================================================
function Panel({ children, style={} }) {
  return (
    <div style={{ background: C.panel, border: `1px solid ${C.border}`, borderRadius: 12, padding: "16px", ...style }}>
      {children}
    </div>
  );
}

function Tag({ color, children }) {
  return (
    <span style={{ background: color+"22", color, border: `1px solid ${color}66`, borderRadius: 6, padding: "2px 8px", fontSize: 11, fontWeight: 700, letterSpacing: 0.5 }}>
      {children}
    </span>
  );
}

function Stat({ label, value, color=C.accent2 }) {
  return (
    <div style={{ textAlign:"center" }}>
      <div style={{ fontSize: 22, fontWeight: 800, color, fontFamily:"monospace" }}>{value}</div>
      <div style={{ fontSize: 11, color: C.muted, marginTop: 2 }}>{label}</div>
    </div>
  );
}

// ============================================================
// MAP COMPONENT
// ============================================================
function TSPMap({ subset, route, animStep=-1, highlight=null }) {
  const mat = route ? buildCostMatrix(subset, "midday") : null;
  const routeNames = route ? route.map(i => subset[i]) : [];
  
  // Color gradient for route
  function routeColor(idx, total) {
    const t = idx / Math.max(total - 1, 1);
    const r = Math.round(91 + (255-91)*t);
    const g = Math.round(141 + (107-141)*t);
    const b = Math.round(238 + (107-238)*t);
    return `rgb(${r},${g},${b})`;
  }

  const segments = [];
  if (route && route.length > 1) {
    const display = animStep >= 0 ? route.slice(0, animStep + 2) : route;
    for (let i = 0; i < display.length - 1; i++) {
      const c1 = subset[display[i]], c2 = subset[display[i+1]];
      const p1 = proj(COORDS[c1].lat, COORDS[c1].lon);
      const p2 = proj(COORDS[c2].lat, COORDS[c2].lon);
      segments.push({ p1, p2, c1, c2, idx: i });
    }
  }

  return (
    <svg width={MAP_W} height={MAP_H} style={{ borderRadius: 10, background: "#0d1020" }}>
      {/* Grid lines */}
      {[50,51,52,53,54,55,56].map(lat => {
        const { y } = proj(lat, 0);
        return <line key={lat} x1={0} y1={y} x2={MAP_W} y2={y} stroke="#1e2040" strokeWidth={1} />;
      })}
      {[-6,-4,-2,0,2].map(lon => {
        const { x } = proj(0, lon);
        return <line key={lon} x1={x} y1={0} x2={x} y2={MAP_H} stroke="#1e2040" strokeWidth={1} />;
      })}

      {/* Route lines */}
      {segments.map((s, i) => (
        <g key={i}>
          <line x1={s.p1.x} y1={s.p1.y} x2={s.p2.x} y2={s.p2.y}
            stroke={routeColor(i, route.length)} strokeWidth={2.5} strokeLinecap="round" opacity={0.9} />
        </g>
      ))}

      {/* All cities in subset */}
      {subset.map((city) => {
        const { x, y } = proj(COORDS[city].lat, COORDS[city].lon);
        const r = 6 + CONGESTION[city] * 4;
        const isHL = highlight === city;
        return (
          <g key={city}>
            {isHL && <circle cx={x} cy={y} r={r+8} fill={CONGESTION_COLORS[city]} opacity={0.2} />}
            <circle cx={x} cy={y} r={r} fill={CONGESTION_COLORS[city]}
              stroke={isHL ? "#fff" : "#1a1a2e"} strokeWidth={isHL ? 2.5 : 1.5} />
            <text x={x+r+4} y={y+4} fontSize={10} fill="#e2e4f0" fontWeight="bold"
              style={{ textShadow:"0 0 4px #000" }}>{city}</text>
          </g>
        );
      })}

      {/* Animated vehicle */}
      {animStep >= 0 && animStep < route.length - 1 && (() => {
        const c = subset[route[animStep + 1]];
        const { x, y } = proj(COORDS[c].lat, COORDS[c].lon);
        return (
          <g>
            <circle cx={x} cy={y} r={12} fill="none" stroke="#00e5c3" strokeWidth={2} opacity={0.6} />
            <circle cx={x} cy={y} r={6} fill="#00e5c3" />
          </g>
        );
      })()}

      {/* Legend */}
      <g transform="translate(8,8)">
        {[["#ff4444","High congestion"],["#ff9900","Medium"],["#ffdd00","Slight"],["#44cc44","Low"]].map(([c,l],i) => (
          <g key={i} transform={`translate(0,${i*18})`}>
            <circle cx={6} cy={6} r={5} fill={c} />
            <text x={14} y={10} fontSize={9} fill="#aaaacc">{l}</text>
          </g>
        ))}
      </g>
    </svg>
  );
}

// ============================================================
// TAB: ROUTE SOLVER
// ============================================================
function RouteSolver() {
  const [selected, setSelected] = useState(new Set(CITIES));
  const [tod, setTod] = useState("midday");
  const [algo, setAlgo] = useState("2opt");
  const [result, setResult] = useState(null);
  const [animStep, setAnimStep] = useState(-1);
  const [playing, setPlaying] = useState(false);
  const animRef = useRef(null);

  const subset = CITIES.filter(c => selected.has(c));

  function solve() {
    if (subset.length < 3) return;
    const mat = buildCostMatrix(subset, tod);
    let res;
    if (algo === "nn") {
      const r = solveTSPNN(mat);
      res = { route: r.route, cost: r.cost, label: "Nearest Neighbour" };
    } else if (algo === "2opt") {
      const nn = solveTSPNN(mat);
      const opt = twoOpt(nn.route, mat);
      res = { route: opt.route, cost: opt.cost, label: "NN + 2-Opt" };
    } else {
      const sa = solveSimAnneal(mat);
      res = { route: sa.route, cost: sa.cost, label: "Simulated Annealing" };
    }
    setResult(res);
    setAnimStep(-1);
    setPlaying(false);
  }

  function togglePlay() {
    if (!result) return;
    setPlaying(p => {
      if (!p) setAnimStep(0);
      return !p;
    });
  }

  useEffect(() => {
    if (playing && result) {
      animRef.current = setInterval(() => {
        setAnimStep(s => {
          if (s >= result.route.length - 2) { setPlaying(false); clearInterval(animRef.current); return s; }
          return s + 1;
        });
      }, 800);
    }
    return () => clearInterval(animRef.current);
  }, [playing, result]);

  const routeNames = result ? result.route.map(i => subset[i]) : [];

  return (
    <div style={{ display:"grid", gridTemplateColumns:"1fr 1fr", gap:16 }}>
      {/* Controls */}
      <Panel>
        <h3 style={{ color:C.accent, margin:"0 0 12px", fontSize:14, letterSpacing:1 }}>⚙️ CONFIGURATION</h3>
        
        <div style={{ marginBottom:12 }}>
          <div style={{ color:C.muted, fontSize:11, marginBottom:6, letterSpacing:0.5 }}>SELECT CITIES ({subset.length} selected)</div>
          <div style={{ display:"flex", flexWrap:"wrap", gap:6 }}>
            {CITIES.map(c => {
              const sel = selected.has(c);
              return (
                <button key={c} onClick={() => {
                  const ns = new Set(selected);
                  sel ? ns.delete(c) : ns.add(c);
                  setSelected(ns);
                }} style={{
                  padding:"4px 10px", borderRadius:6, fontSize:11, cursor:"pointer", fontWeight:600,
                  background: sel ? CONGESTION_COLORS[c]+"33" : "#1a1c30",
                  border: `1px solid ${sel ? CONGESTION_COLORS[c] : "#333"}`,
                  color: sel ? CONGESTION_COLORS[c] : C.muted,
                }}>
                  {c}
                </button>
              );
            })}
          </div>
        </div>

        <div style={{ marginBottom:12 }}>
          <div style={{ color:C.muted, fontSize:11, marginBottom:6, letterSpacing:0.5 }}>TIME OF DAY</div>
          <div style={{ display:"flex", gap:6, flexWrap:"wrap" }}>
            {Object.entries(TOD_PENALTIES).map(([k,v]) => (
              <button key={k} onClick={() => setTod(k)} style={{
                padding:"4px 10px", borderRadius:6, fontSize:11, cursor:"pointer", fontWeight:600,
                background: tod===k ? C.accent+"33" : "#1a1c30",
                border:`1px solid ${tod===k ? C.accent : "#333"}`,
                color: tod===k ? C.accent : C.muted,
              }}>
                {k.replace("_"," ")} <span style={{color:C.muted}}>×{v}</span>
              </button>
            ))}
          </div>
        </div>

        <div style={{ marginBottom:16 }}>
          <div style={{ color:C.muted, fontSize:11, marginBottom:6, letterSpacing:0.5 }}>ALGORITHM</div>
          <div style={{ display:"flex", gap:6 }}>
            {[["nn","Nearest Neighbour"],["2opt","NN + 2-Opt"],["sa","Sim. Annealing"]].map(([k,l]) => (
              <button key={k} onClick={() => setAlgo(k)} style={{
                padding:"5px 12px", borderRadius:6, fontSize:11, cursor:"pointer", fontWeight:700,
                background: algo===k ? C.accent2+"22" : "#1a1c30",
                border:`1px solid ${algo===k ? C.accent2 : "#333"}`,
                color: algo===k ? C.accent2 : C.muted,
              }}>{l}</button>
            ))}
          </div>
        </div>

        <button onClick={solve} disabled={subset.length < 3} style={{
          width:"100%", padding:"10px", borderRadius:8, fontSize:13, fontWeight:800,
          background: subset.length>=3 ? `linear-gradient(135deg,${C.accent},${C.accent2})` : "#333",
          border:"none", color:"#fff", cursor: subset.length>=3 ? "pointer":"not-allowed", letterSpacing:0.5,
        }}>
          ▶ SOLVE TSP
        </button>

        {result && (
          <div style={{ marginTop:12 }}>
            <div style={{ display:"flex", justifyContent:"space-around", padding:"12px 0", borderTop:`1px solid ${C.border}` }}>
              <Stat label="Total Distance" value={`${result.cost.toFixed(0)} km`} color={C.accent} />
              <Stat label="Algorithm" value={result.label.split(" ")[0]} color={C.accent2} />
              <Stat label="Cities" value={subset.length} color={C.accent4} />
            </div>
            
            <div style={{ fontSize:11, color:C.muted, marginBottom:6 }}>OPTIMAL ROUTE</div>
            <div style={{ background:"#0d0e1a", borderRadius:8, padding:8, fontSize:11, lineHeight:"20px" }}>
              {routeNames.join(" → ")}
            </div>

            <div style={{ marginTop:10, display:"flex", gap:8 }}>
              <button onClick={togglePlay} style={{
                flex:1, padding:"7px", borderRadius:7, fontSize:12, fontWeight:700,
                background: playing ? "#ff6b6b22" : C.accent2+"22",
                border:`1px solid ${playing ? C.accent3 : C.accent2}`,
                color: playing ? C.accent3 : C.accent2, cursor:"pointer",
              }}>
                {playing ? "⏸ Pause" : "▶ Animate Route"}
              </button>
              <button onClick={() => { setAnimStep(-1); setPlaying(false); }} style={{
                padding:"7px 12px", borderRadius:7, fontSize:12, fontWeight:700,
                background:"#1a1c30", border:`1px solid ${C.border}`, color:C.muted, cursor:"pointer",
              }}>↺</button>
            </div>
          </div>
        )}
      </Panel>

      {/* Map */}
      <Panel style={{ padding:12 }}>
        <h3 style={{ color:C.accent, margin:"0 0 10px", fontSize:14, letterSpacing:1 }}>🗺️ UK TSP MAP</h3>
        <TSPMap subset={subset} route={result?.route} animStep={animStep} />
        {animStep >= 0 && result && (
          <div style={{ marginTop:8, textAlign:"center", fontSize:12, color:C.accent2 }}>
            Step {animStep+1}/{result.route.length-1}: {subset[result.route[animStep]]} → {subset[result.route[animStep+1]]}
          </div>
        )}
      </Panel>
    </div>
  );
}

// ============================================================
// TAB: ALGORITHM RACE
// ============================================================
function AlgorithmRace() {
  const [tod, setTod] = useState("midday");
  const [results, setResults] = useState(null);
  const [running, setRunning] = useState(false);

  function runRace() {
    setRunning(true);
    setTimeout(() => {
      const subset = CITIES;
      const mat = buildCostMatrix(subset, tod);
      
      const t0 = performance.now();
      const nn = solveTSPNN(mat);
      const tNN = performance.now() - t0;

      const t1 = performance.now();
      const opt = twoOpt(nn.route, mat);
      const t2opt = performance.now() - t1;

      const t2 = performance.now();
      const sa = solveSimAnneal(mat, 5000);
      const tSA = performance.now() - t2;

      const best = Math.min(nn.cost, opt.cost, sa.cost);
      setResults([
        { name:"Nearest Neighbour", cost:nn.cost, time:tNN, color:C.accent3, route:nn.route.map(i=>subset[i]) },
        { name:"NN + 2-Opt", cost:opt.cost, time:t2opt, color:C.accent, route:opt.route.map(i=>subset[i]) },
        { name:"Simulated Annealing", cost:sa.cost, time:tSA, color:C.accent2, route:sa.route.map(i=>subset[i]) },
      ].map(r => ({ ...r, gap: ((r.cost / best - 1) * 100).toFixed(1) })));
      setRunning(false);
    }, 50);
  }

  const best = results ? Math.min(...results.map(r => r.cost)) : 0;

  return (
    <div style={{ display:"flex", flexDirection:"column", gap:16 }}>
      <Panel>
        <div style={{ display:"flex", alignItems:"center", gap:16, flexWrap:"wrap" }}>
          <h3 style={{ color:C.accent, margin:0, fontSize:14 }}>🏁 ALGORITHM RACE — All 10 UK Cities</h3>
          <div style={{ display:"flex", gap:6 }}>
            {Object.keys(TOD_PENALTIES).map(k => (
              <button key={k} onClick={() => setTod(k)} style={{
                padding:"4px 10px", borderRadius:6, fontSize:11, cursor:"pointer",
                background: tod===k ? C.accent+"33" : "#1a1c30",
                border:`1px solid ${tod===k ? C.accent : "#333"}`,
                color: tod===k ? C.accent : C.muted,
              }}>{k.replace("_"," ")}</button>
            ))}
          </div>
          <button onClick={runRace} disabled={running} style={{
            padding:"8px 20px", borderRadius:8, fontSize:13, fontWeight:800, cursor:"pointer",
            background:`linear-gradient(135deg,${C.accent3},${C.accent4})`,
            border:"none", color:"#1a1a2e",
          }}>
            {running ? "Racing..." : "🏁 START RACE"}
          </button>
        </div>
      </Panel>

      {results && (
        <>
          <div style={{ display:"grid", gridTemplateColumns:"repeat(3,1fr)", gap:16 }}>
            {results.map((r, i) => (
              <Panel key={r.name} style={{ borderColor: r.cost === best ? r.color : C.border }}>
                <div style={{ display:"flex", justifyContent:"space-between", alignItems:"start", marginBottom:12 }}>
                  <div>
                    <div style={{ fontSize:12, fontWeight:800, color:r.color }}>{r.name}</div>
                    {r.cost === best && <Tag color={C.accent4}>🏆 WINNER</Tag>}
                  </div>
                  <div style={{ fontSize:28, fontWeight:900, color:r.color, fontFamily:"monospace" }}>
                    {i === 0 ? "🥇" : i === 1 ? "🥈" : "🥉"}
                  </div>
                </div>
                <div style={{ display:"grid", gridTemplateColumns:"1fr 1fr 1fr", gap:8 }}>
                  <Stat label="Distance" value={`${r.cost.toFixed(0)}km`} color={r.color} />
                  <Stat label="vs Best" value={`+${r.gap}%`} color={r.gap > 0 ? C.accent3 : C.accent2} />
                  <Stat label="Time" value={`${r.time.toFixed(0)}ms`} color={C.muted} />
                </div>
                
                {/* Bar showing relative cost */}
                <div style={{ marginTop:12, background:"#0d0e1a", borderRadius:6, height:6, overflow:"hidden" }}>
                  <div style={{ height:"100%", width:`${(best/r.cost*100)}%`, background:r.color, borderRadius:6, transition:"width 0.8s" }} />
                </div>
                
                <div style={{ marginTop:10, fontSize:10, color:C.muted, lineHeight:"16px" }}>
                  {r.route.slice(0,5).join("→")}...
                </div>
              </Panel>
            ))}
          </div>

          <Panel>
            <h4 style={{ color:C.muted, margin:"0 0 12px", fontSize:12 }}>📊 DISTANCE COMPARISON</h4>
            <div style={{ display:"flex", alignItems:"flex-end", gap:16, height:120, padding:"0 8px" }}>
              {results.map(r => {
                const h = (r.cost / Math.max(...results.map(x=>x.cost))) * 100;
                return (
                  <div key={r.name} style={{ flex:1, display:"flex", flexDirection:"column", alignItems:"center", gap:6 }}>
                    <div style={{ fontSize:11, color:r.color, fontWeight:700 }}>{r.cost.toFixed(0)}</div>
                    <div style={{ width:"100%", background:r.color+"33", border:`1px solid ${r.color}`, borderRadius:"4px 4px 0 0", height:`${h}%`, display:"flex", alignItems:"flex-end", justifyContent:"center", transition:"height 0.8s" }} />
                    <div style={{ fontSize:10, color:C.muted, textAlign:"center" }}>{r.name.split(" ").slice(0,2).join(" ")}</div>
                  </div>
                );
              })}
            </div>
          </Panel>
        </>
      )}
    </div>
  );
}

// ============================================================
// TAB: COST HEATMAP
// ============================================================
function CostHeatmap() {
  const [tod, setTod] = useState("midday");
  const mat = buildCostMatrix(CITIES, tod);
  const flat = mat.flat().filter(v => v > 0);
  const minV = Math.min(...flat), maxV = Math.max(...flat);

  function heatColor(v) {
    if (v === 0) return "#0d0e1a";
    const t = (v - minV) / (maxV - minV);
    const r = Math.round(13 + t * (255 - 13));
    const g = Math.round(14 + (1-t) * (229 - 14));
    const b = Math.round(26 + (1-t) * (195 - 26));
    return `rgb(${r},${g},${b})`;
  }

  const CELL = 38;
  return (
    <div style={{ display:"flex", flexDirection:"column", gap:16 }}>
      <Panel>
        <div style={{ display:"flex", alignItems:"center", gap:12, flexWrap:"wrap" }}>
          <h3 style={{ color:C.accent, margin:0, fontSize:14 }}>🌡️ ADJUSTED COST MATRIX (km)</h3>
          <div style={{ display:"flex", gap:6 }}>
            {Object.entries(TOD_PENALTIES).map(([k,v]) => (
              <button key={k} onClick={() => setTod(k)} style={{
                padding:"4px 10px", borderRadius:6, fontSize:11, cursor:"pointer",
                background:tod===k?C.accent+"33":"#1a1c30", border:`1px solid ${tod===k?C.accent:"#333"}`, color:tod===k?C.accent:C.muted,
              }}>{k.replace("_"," ")} ×{v}</button>
            ))}
          </div>
        </div>
      </Panel>

      <Panel style={{ overflowX:"auto" }}>
        <table style={{ borderCollapse:"collapse", fontSize:11 }}>
          <thead>
            <tr>
              <th style={{ width:CELL, minWidth:CELL }}></th>
              {CITIES.map(c => (
                <th key={c} style={{ width:CELL, padding:"4px 2px", color:CONGESTION_COLORS[c], fontWeight:700, fontSize:9, textAlign:"center", transform:"rotate(-30deg)", transformOrigin:"bottom left", height:70, whiteSpace:"nowrap" }}>
                  {c}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {CITIES.map((c1, i) => (
              <tr key={c1}>
                <td style={{ color:CONGESTION_COLORS[c1], fontWeight:700, fontSize:10, paddingRight:6, whiteSpace:"nowrap" }}>{c1}</td>
                {CITIES.map((c2, j) => {
                  const v = mat[i][j];
                  return (
                    <td key={c2} style={{
                      width:CELL, height:CELL, textAlign:"center", fontSize:9, fontWeight:600,
                      background:heatColor(v), color: v > 0 ? (((v-minV)/(maxV-minV)) > 0.6 ? "#fff" : "#000") : "#555",
                      border:`1px solid #1a1a2e`,
                    }}>
                      {v > 0 ? Math.round(v) : "—"}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
        <div style={{ display:"flex", alignItems:"center", gap:8, marginTop:12 }}>
          <span style={{ fontSize:10, color:C.muted }}>Low</span>
          <div style={{ flex:1, height:10, borderRadius:4, background:"linear-gradient(90deg,#0de5c3,#ff0d0d)" }} />
          <span style={{ fontSize:10, color:C.muted }}>High</span>
          <span style={{ fontSize:10, color:C.muted, marginLeft:8 }}>Range: {Math.round(minV)}–{Math.round(maxV)} km</span>
        </div>
      </Panel>
    </div>
  );
}

// ============================================================
// TAB: SA CONVERGENCE
// ============================================================
function SAConvergence() {
  const [tod, setTod] = useState("midday");
  const [runs, setRuns] = useState(null);
  const [running, setRunning] = useState(false);

  function doRun() {
    setRunning(true);
    setTimeout(() => {
      const subset = CITIES;
      const mat = buildCostMatrix(subset, tod);
      const allRuns = [];
      for (let r = 0; r < 3; r++) {
        const sa = solveSimAnneal(mat, 4000);
        allRuns.push(sa.steps);
      }
      setRuns(allRuns);
      setRunning(false);
    }, 50);
  }

  const COLORS = [C.accent, C.accent2, C.accent4];
  const W = 600, H = 200;

  let minC = Infinity, maxC = 0;
  if (runs) {
    runs.forEach(run => run.forEach(s => { minC = Math.min(minC, s.cost); maxC = Math.max(maxC, s.cost); }));
  }

  return (
    <div style={{ display:"flex", flexDirection:"column", gap:16 }}>
      <Panel>
        <div style={{ display:"flex", alignItems:"center", gap:12, flexWrap:"wrap" }}>
          <h3 style={{ color:C.accent, margin:0, fontSize:14 }}>📈 SIMULATED ANNEALING CONVERGENCE</h3>
          <div style={{ display:"flex", gap:6 }}>
            {Object.keys(TOD_PENALTIES).map(k => (
              <button key={k} onClick={() => setTod(k)} style={{
                padding:"4px 10px", borderRadius:6, fontSize:11, cursor:"pointer",
                background:tod===k?C.accent+"33":"#1a1c30", border:`1px solid ${tod===k?C.accent:"#333"}`, color:tod===k?C.accent:C.muted,
              }}>{k.replace("_"," ")}</button>
            ))}
          </div>
          <button onClick={doRun} disabled={running} style={{
            padding:"8px 18px", borderRadius:8, fontSize:12, fontWeight:800, cursor:"pointer",
            background:`linear-gradient(135deg,${C.accent},${C.accent2})`, border:"none", color:"#fff",
          }}>
            {running ? "Running..." : "▶ Run 3 SA Trials"}
          </button>
        </div>
      </Panel>

      {runs && (
        <>
          <Panel>
            <h4 style={{ color:C.muted, margin:"0 0 10px", fontSize:12 }}>BEST COST vs ITERATION</h4>
            <svg width={W} height={H} style={{ overflow:"visible" }}>
              {/* Y-axis grid */}
              {[0,0.25,0.5,0.75,1].map(t => {
                const y = t * H;
                const v = Math.round(maxC - t * (maxC - minC));
                return (
                  <g key={t}>
                    <line x1={0} y1={y} x2={W} y2={y} stroke="#1e2040" strokeWidth={1} />
                    <text x={-4} y={y+4} fontSize={9} fill={C.muted} textAnchor="end">{v}</text>
                  </g>
                );
              })}
              {runs.map((run, ri) => {
                const pts = run.map((s, i) => {
                  const x = (i / (run.length - 1)) * W;
                  const y = H - ((s.cost - minC) / (maxC - minC)) * H;
                  return `${x},${y}`;
                }).join(" ");
                return <polyline key={ri} points={pts} fill="none" stroke={COLORS[ri]} strokeWidth={1.8} opacity={0.85} />;
              })}
              <text x={W} y={H+20} fontSize={9} fill={C.muted} textAnchor="end">iteration →</text>
              <text x={-30} y={-5} fontSize={9} fill={C.muted}>cost (km)</text>
            </svg>
            <div style={{ display:"flex", gap:16, marginTop:8 }}>
              {runs.map((run, ri) => (
                <div key={ri} style={{ display:"flex", alignItems:"center", gap:6 }}>
                  <div style={{ width:20, height:3, background:COLORS[ri], borderRadius:2 }} />
                  <span style={{ fontSize:11, color:COLORS[ri] }}>Trial {ri+1}: {run[run.length-1].cost.toFixed(0)} km</span>
                </div>
              ))}
            </div>
          </Panel>

          <Panel>
            <h4 style={{ color:C.muted, margin:"0 0 10px", fontSize:12 }}>TEMPERATURE vs ITERATION</h4>
            <svg width={W} height={120}>
              {runs.slice(0,1).map((run, ri) => {
                const maxT = run[0].T;
                const pts = run.map((s, i) => {
                  const x = (i / (run.length-1)) * W;
                  const y = 120 - (s.T / maxT) * 115;
                  return `${x},${y}`;
                }).join(" ");
                return <polyline key={ri} points={pts} fill="none" stroke={C.accent4} strokeWidth={2} />;
              })}
              <text x={W/2} y={115} fontSize={9} fill={C.muted} textAnchor="middle">Temperature decays → acceptance of bad moves decreases → exploitation phase</text>
            </svg>
          </Panel>
        </>
      )}
    </div>
  );
}

// ============================================================
// TAB: CITY INSPECTOR
// ============================================================
function CityInspector() {
  const [cityA, setCityA] = useState("London");
  const [cityB, setCityB] = useState("Manchester");
  const [tod, setTod] = useState("midday");

  const baseDist = haversine(COORDS[cityA].lat,COORDS[cityA].lon,COORDS[cityB].lat,COORDS[cityB].lon);
  const pen = TOD_PENALTIES[tod];
  const adjDist = baseDist * ((CONGESTION[cityA]+CONGESTION[cityB])/2) * pen;
  const overhead = ((adjDist/baseDist - 1)*100).toFixed(1);

  const allDistances = CITIES.filter(c => c !== cityA).map(c => {
    const d = haversine(COORDS[cityA].lat,COORDS[cityA].lon,COORDS[c].lat,COORDS[c].lon);
    const adj = d * ((CONGESTION[cityA]+CONGESTION[c])/2) * pen;
    return { city:c, base:d, adj, congestion:CONGESTION[c] };
  }).sort((a,b) => a.adj - b.adj);

  return (
    <div style={{ display:"grid", gridTemplateColumns:"1fr 1fr", gap:16 }}>
      <div style={{ display:"flex", flexDirection:"column", gap:16 }}>
        <Panel>
          <h3 style={{ color:C.accent, margin:"0 0 12px", fontSize:14 }}>🔍 CITY PAIR ANALYSIS</h3>
          
          <div style={{ display:"grid", gridTemplateColumns:"1fr 1fr", gap:10, marginBottom:12 }}>
            {[["From", cityA, setCityA],["To", cityB, setCityB]].map(([label, val, set]) => (
              <div key={label}>
                <div style={{ color:C.muted, fontSize:11, marginBottom:4 }}>{label}</div>
                <select value={val} onChange={e => set(e.target.value)} style={{
                  width:"100%", padding:"6px 8px", background:"#1a1c30", border:`1px solid ${C.border}`,
                  color:C.text, borderRadius:6, fontSize:12,
                }}>
                  {CITIES.map(c => <option key={c} value={c}>{c}</option>)}
                </select>
              </div>
            ))}
          </div>

          <div style={{ marginBottom:12 }}>
            <div style={{ color:C.muted, fontSize:11, marginBottom:6 }}>TIME OF DAY</div>
            <div style={{ display:"flex", gap:4, flexWrap:"wrap" }}>
              {Object.entries(TOD_PENALTIES).map(([k,v]) => (
                <button key={k} onClick={() => setTod(k)} style={{
                  padding:"3px 8px", borderRadius:5, fontSize:10, cursor:"pointer",
                  background:tod===k?C.accent+"33":"#1a1c30", border:`1px solid ${tod===k?C.accent:"#333"}`, color:tod===k?C.accent:C.muted,
                }}>{k.replace("_"," ")}</button>
              ))}
            </div>
          </div>

          <div style={{ display:"grid", gridTemplateColumns:"1fr 1fr", gap:8 }}>
            <div style={{ background:"#0d0e1a", borderRadius:8, padding:12 }}>
              <div style={{ color:C.muted, fontSize:10, marginBottom:4 }}>BASE DISTANCE</div>
              <div style={{ fontSize:20, fontWeight:800, color:C.text, fontFamily:"monospace" }}>{baseDist.toFixed(1)} km</div>
            </div>
            <div style={{ background:"#0d0e1a", borderRadius:8, padding:12 }}>
              <div style={{ color:C.muted, fontSize:10, marginBottom:4 }}>ADJUSTED COST</div>
              <div style={{ fontSize:20, fontWeight:800, color:C.accent2, fontFamily:"monospace" }}>{adjDist.toFixed(1)} km</div>
            </div>
            <div style={{ background:"#0d0e1a", borderRadius:8, padding:12 }}>
              <div style={{ color:C.muted, fontSize:10, marginBottom:4 }}>OVERHEAD</div>
              <div style={{ fontSize:20, fontWeight:800, color:C.accent4, fontFamily:"monospace" }}>+{overhead}%</div>
            </div>
            <div style={{ background:"#0d0e1a", borderRadius:8, padding:12 }}>
              <div style={{ color:C.muted, fontSize:10, marginBottom:4 }}>TOD PENALTY</div>
              <div style={{ fontSize:20, fontWeight:800, color:C.accent3, fontFamily:"monospace" }}>×{pen}</div>
            </div>
          </div>

          <div style={{ marginTop:12, padding:10, background:"#0d0e1a", borderRadius:8, fontSize:11, color:C.muted, lineHeight:"18px" }}>
            <span style={{ color:CONGESTION_COLORS[cityA] }}>{cityA}</span> (cong ×{CONGESTION[cityA]}) ↔ 
            <span style={{ color:CONGESTION_COLORS[cityB] }}> {cityB}</span> (cong ×{CONGESTION[cityB]}) at 
            <span style={{ color:C.accent }}> {tod.replace("_"," ")}</span>:
            avg congestion = ×{((CONGESTION[cityA]+CONGESTION[cityB])/2).toFixed(2)}, 
            tod penalty = ×{pen}, combined = ×{(((CONGESTION[cityA]+CONGESTION[cityB])/2)*pen).toFixed(2)}
          </div>
        </Panel>
      </div>

      <Panel>
        <h3 style={{ color:C.accent, margin:"0 0 12px", fontSize:14 }}>📍 ALL DISTANCES FROM {cityA.toUpperCase()}</h3>
        <div style={{ display:"flex", flexDirection:"column", gap:4 }}>
          {allDistances.map((r, i) => {
            const maxAdj = allDistances[allDistances.length-1].adj;
            return (
              <div key={r.city} style={{ display:"flex", alignItems:"center", gap:8 }}>
                <div style={{ width:14, fontSize:10, color:C.muted, textAlign:"right" }}>{i+1}</div>
                <div style={{ width:80, fontSize:11, color:CONGESTION_COLORS[r.city], fontWeight:700 }}>{r.city}</div>
                <div style={{ flex:1, background:"#0d0e1a", borderRadius:4, height:18, overflow:"hidden", position:"relative" }}>
                  <div style={{ height:"100%", width:`${r.adj/maxAdj*100}%`, background:`${CONGESTION_COLORS[r.city]}55`, borderRadius:4 }} />
                  <span style={{ position:"absolute", left:6, top:2, fontSize:10, color:C.text }}>{r.adj.toFixed(0)} km adj ({r.base.toFixed(0)} base)</span>
                </div>
              </div>
            );
          })}
        </div>
      </Panel>
    </div>
  );
}

// ============================================================
// TAB: AI EXPLAIN
// ============================================================
function AIExplain() {
  const [prompt, setPrompt] = useState("");
  const [loading, setLoading] = useState(false);
  const [answer, setAnswer] = useState("");
  const [error, setError] = useState("");

  const QUICK = [
    "Explain how 2-Opt improves a TSP solution step by step",
    "Why does congestion affect the TSP optimal route?",
    "What is Simulated Annealing and why does temperature matter?",
    "Compare Nearest Neighbour vs 2-Opt for UK city routing",
    "How would adding more cities change algorithm performance?",
    "Why is TSP NP-hard and what does that mean in practice?",
    "Explain the haversine formula used for city distances",
    "How does time-of-day penalty affect route selection?",
  ];

  async function ask(q) {
    const question = q || prompt;
    if (!question.trim()) return;
    setLoading(true);
    setAnswer("");
    setError("");
    try {
      const sys = `You are an expert in combinatorial optimisation, machine learning, and transportation routing. 
      The user is exploring a TSP (Travelling Salesman Problem) optimization notebook for UK cities (London, Birmingham, Manchester, Leeds, Liverpool, Bristol, Newcastle, Sheffield, Nottingham, Cardiff).
      The notebook uses: Haversine distance, congestion multipliers per city, time-of-day penalties (morning_peak×1.3, midday×1.0, evening_peak×1.2, night×0.8), OR-Tools solver, Nearest Neighbour heuristic, 2-Opt improvement, Simulated Annealing, and a PyTorch MLP to predict optimal route cost.
      Give clear, insightful, educational answers with specific numbers or examples when relevant. Keep answers concise but substantive (150-250 words).`;

      const res = await fetch("https://api.anthropic.com/v1/messages", {
        method:"POST",
        headers:{"Content-Type":"application/json"},
        body:JSON.stringify({
          model:"claude-sonnet-4-20250514",
          max_tokens:1000,
          system: sys,
          messages:[{ role:"user", content: question }]
        })
      });
      const data = await res.json();
      const txt = data.content?.map(b => b.text||"").join("") || "No response.";
      setAnswer(txt);
    } catch(e) {
      setError("API error: " + e.message);
    }
    setLoading(false);
  }

  return (
    <div style={{ display:"flex", flexDirection:"column", gap:16 }}>
      <Panel>
        <h3 style={{ color:C.accent, margin:"0 0 12px", fontSize:14 }}>🤖 AI EXPLANATION ENGINE</h3>
        <div style={{ display:"flex", flexWrap:"wrap", gap:6, marginBottom:12 }}>
          {QUICK.map(q => (
            <button key={q} onClick={() => { setPrompt(q); ask(q); }} style={{
              padding:"5px 10px", borderRadius:6, fontSize:10, cursor:"pointer", textAlign:"left",
              background:C.highlight, border:`1px solid ${C.border}`, color:C.muted,
              maxWidth:260,
            }}>{q}</button>
          ))}
        </div>
        <div style={{ display:"flex", gap:8 }}>
          <input value={prompt} onChange={e => setPrompt(e.target.value)}
            onKeyDown={e => e.key==="Enter" && ask()}
            placeholder="Ask anything about TSP, ML, algorithms, or this notebook..."
            style={{
              flex:1, padding:"9px 12px", background:"#0d0e1a", border:`1px solid ${C.border}`,
              color:C.text, borderRadius:8, fontSize:12, outline:"none",
            }}
          />
          <button onClick={() => ask()} disabled={loading} style={{
            padding:"9px 18px", borderRadius:8, fontSize:12, fontWeight:700, cursor:"pointer",
            background:`linear-gradient(135deg,${C.accent},${C.accent2})`, border:"none", color:"#fff",
            opacity: loading ? 0.6 : 1,
          }}>{loading ? "..." : "Ask"}</button>
        </div>
      </Panel>

      {(loading || answer || error) && (
        <Panel style={{ borderColor: answer ? C.accent2 : C.accent3 }}>
          {loading && (
            <div style={{ display:"flex", gap:12, alignItems:"center", color:C.muted }}>
              <div style={{ width:20, height:20, borderRadius:"50%", border:`2px solid ${C.accent}`, borderTopColor:"transparent", animation:"spin 1s linear infinite" }} />
              Generating explanation...
            </div>
          )}
          {error && <div style={{ color:C.accent3, fontSize:12 }}>{error}</div>}
          {answer && (
            <div>
              <div style={{ color:C.accent2, fontSize:11, fontWeight:700, marginBottom:10, letterSpacing:0.5 }}>AI ANALYSIS</div>
              <div style={{ color:C.text, fontSize:13, lineHeight:"22px", whiteSpace:"pre-wrap" }}>{answer}</div>
            </div>
          )}
        </Panel>
      )}

      <style>{`@keyframes spin { to { transform:rotate(360deg) } }`}</style>
    </div>
  );
}

// ============================================================
// MAIN APP
// ============================================================
export default function App() {
  const [tab, setTab] = useState(0);

  const PANELS = [RouteSolver, AlgorithmRace, CostHeatmap, SAConvergence, CityInspector, AIExplain];
  const ActivePanel = PANELS[tab];
  const ICONS = ["🗺️","🏁","🌡️","📈","🔍","🤖"];

  return (
    <div style={{ minHeight:"100vh", background:C.bg, color:C.text, fontFamily:"'DM Mono',monospace,sans-serif", padding:20 }}>
      {/* Header */}
      <div style={{ marginBottom:20 }}>
        <div style={{ fontSize:11, color:C.muted, letterSpacing:2, marginBottom:4 }}>AURELIUS TSP / ML OPTIMISATION</div>
        <h1 style={{ margin:0, fontSize:22, fontWeight:900, background:`linear-gradient(90deg,${C.accent},${C.accent2})`, WebkitBackgroundClip:"text", WebkitTextFillColor:"transparent" }}>
          Interactive Investigation Dashboard
        </h1>
        <div style={{ fontSize:11, color:C.muted, marginTop:4 }}>
          UK Cities · Haversine Distance · Congestion Factors · Time-of-Day Penalties · TSP Heuristics · ML Prediction
        </div>
      </div>

      {/* Tabs */}
      <div style={{ display:"flex", gap:4, marginBottom:16, borderBottom:`1px solid ${C.border}`, paddingBottom:0, overflowX:"auto" }}>
        {TABS.map((t, i) => (
          <button key={t} onClick={() => setTab(i)} style={{
            padding:"8px 14px", border:"none", borderRadius:"8px 8px 0 0", cursor:"pointer",
            background: tab===i ? C.accent+"22" : "transparent",
            borderBottom: tab===i ? `2px solid ${C.accent}` : "2px solid transparent",
            color: tab===i ? C.accent : C.muted,
            fontSize:12, fontWeight:700, whiteSpace:"nowrap",
          }}>
            {ICONS[i]} {t}
          </button>
        ))}
      </div>

      {/* Active Panel */}
      <ActivePanel />
    </div>
  );
}
