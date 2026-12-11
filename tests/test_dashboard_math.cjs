const test=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const W=require('../dashboard_ui/decisions.js');
const D=JSON.parse(fs.readFileSync(path.join(__dirname,'../demo/analysis.json'),'utf8'));
const GOLDEN=JSON.parse(fs.readFileSync(path.join(__dirname,'fixtures/tariff_golden.json'),'utf8'));
const SCHEMA=JSON.parse(fs.readFileSync(path.join(__dirname,'../src/wattwise/tariff_schedule.json'),'utf8'));
const close=(a,b,eps=1e-7)=>assert.ok(Math.abs(a-b)<eps,`${a} differs from ${b}`);
const bill=D.bills.at(-1);
test('zero intervention has zero savings and identical load',()=>{
 const r=W.simulate(D.intervals,bill,0,0,4,D.holidays,{allowUnresolvedDst:true});
 close(r.savings,0);close(r.totalKwhBefore,r.totalKwhAfter);
});
test('shifting conserves energy and respects receiving capacity',()=>{
 const r=W.simulate(D.intervals,bill,.4,0,4,D.holidays,{allowUnresolvedDst:true});
 close(r.totalKwhBefore,r.totalKwhAfter);assert.ok(r.savings>=0);
 r.rows.forEach((v,i)=>{if(r.modified[i]>v.kwh+1e-8)assert.ok(r.modified[i]<=1+1e-8);});
});
test('combined reduction and shifting do not double count energy',()=>{
 const r=W.simulate(D.intervals,bill,.5,20,4,D.holidays,{allowUnresolvedDst:true});
 close(r.totalKwhBefore-r.totalKwhAfter,r.removed);
 assert.ok(r.modified.every(v=>v>=-1e-8));
 const extreme=W.simulate(D.intervals,bill,1,10000,4,D.holidays,{allowUnresolvedDst:true});
 close(extreme.totalKwhAfter,0);close(extreme.shifted,0);
});
test('full shifting cannot exceed historical premium ceiling',()=>{
 const r=W.simulate(D.intervals,bill,1,0,100,D.holidays,{allowUnresolvedDst:true});
 close(r.savings,bill.shift_ceiling);
});
test('JavaScript and Python tariff replay agree',()=>{
 const rows=W.reprice(D.intervals,.139822,D.holidays,{allowUnresolvedDst:true});
 for(const r of rows)close(r.total,D.tariffs.find(x=>x.plan===r.plan).subtotal_usd,1e-6);
});
test('task scheduling preserves consecutive cycle and obeys deadline',()=>{
 const r=W.schedule('2026-10-20',1,1.5,15,24,.139822,D.holidays);
 assert.equal(r.best.slot,19*4);close(r.energy,1.5);
 assert.ok(r.best.slot+r.length<=96);assert.ok(r.best.cost<r.earliest.cost);
 assert.throws(()=>W.schedule('2026-10-20',1,5,15,19,.1,D.holidays));
});
test('holiday tasks do not claim an artificial peak saving',()=>{
 const r=W.schedule('2025-11-27',1,1,15,24,.139822,D.holidays);
 close(r.best.cost,r.earliest.cost);
});
test('bill attribution reconciles to total accounting change',()=>{
 const a=D.bills.at(-2),b=D.bills.at(-1),v=W.shapley(a,b);
 close(W.sum(v.values),b.reconstructed-a.reconstructed);
});
test('invalid nonfinite intervention inputs fail clearly',()=>{
 assert.throws(()=>W.simulate(D.intervals,bill,NaN,0,4,D.holidays));
 assert.throws(()=>W.simulate(D.intervals,bill,.2,-2,4,D.holidays));
 assert.throws(()=>W.reprice(D.intervals,-.1,D.holidays));
});
test('intervention matching uses earlier controls and refuses weak overlap',()=>{
 const r=W.matchIntervention(D.daily,D.weather,'2026-09-10');
 if(r.ready){assert.ok(r.matched>=14);for(const m of r.matches)assert.ok(m.controls.every(d=>d<'2026-09-10'));}
 const early=W.matchIntervention(D.daily,D.weather,'2025-09-20');
 assert.equal(early.ready,false);
});
test('browser tariff kernel matches the pinned golden vectors',()=>{
 assert.ok(GOLDEN.fixtures.length>=24);
 for(const f of GOLDEN.fixtures){
  const price=W.price(f.timestamp,f.plan,Number(f.supply_usd_per_kwh),D.holidays);
  close(price,Number(f.expected_price_usd_per_kwh),1e-9);
  close(price*Number(f.kwh),Number(f.expected_cost_usd),0.01);
 }
});
test('browser tariff table is the versioned schema table, not a copy',()=>{
 assert.equal(W.tariffSchedule.version,SCHEMA.version);
 assert.equal(W.tariffSchedule.effectiveFrom,SCHEMA.effective_from);
 for(const plan of ['194','195']){
  for(const season of ['summer','nonsummer']){
   for(const bucket of Object.keys(SCHEMA.plans[plan][season])){
    const cell=SCHEMA.plans[plan][season][bucket];
    const got=W.tariffSchedule.plans[plan][season][bucket];
    assert.deepEqual(got,[cell.delivery,cell.supply_multiplier]);
   }
  }
 }
 assert.deepEqual(W.tariffSchedule.plans['180'],
  [SCHEMA.plans['180'].delivery,SCHEMA.plans['180'].summer_high_delivery,SCHEMA.plans['180'].tier_kwh]);
});
test('invalid local times are rejected, never silently mapped',()=>{
 for(const bad of GOLDEN.invalid_timestamps){
  assert.throws(()=>W.price(bad.timestamp,'194',0.139822,D.holidays),/invalid|nonexistent|ambiguous/i,bad.timestamp);
  assert.throws(()=>W.validateTimestamp(bad.timestamp));
 }
 assert.throws(()=>W.price('2026-03-08T02:30','194',0.139822,D.holidays),/nonexistent/i);
 assert.throws(()=>W.price('2026-11-01T01:30','194',0.139822,D.holidays),/ambiguous/i);
});
test('absent tariff history is explicitly unknown in the browser kernel',()=>{
 assert.equal(W.scheduleVersion('2026-01-01T00:00'),'2026.1');
 assert.equal(W.scheduleVersion('2026-12-31T23:45'),'2026.1');
 assert.equal(W.scheduleVersion('2027-06-15T16:00'),'2026.1');
 assert.equal(W.scheduleVersion('2025-06-15T16:00'),null);
 assert.equal(W.scheduleVersion('2025-12-31T16:00'),null);
});
test('summer tier crossing splits the interval in the browser replay',()=>{
 const bill=GOLDEN.tier_crossing_bill_180;
 const data={timestamps:bill.intervals.map(r=>r.timestamp),kwh:bill.intervals.map(r=>Number(r.kwh))};
 const rows=W.reprice(data,Number(GOLDEN.supply_usd_per_kwh),D.holidays);
 close(rows.find(r=>r.plan==='180').energy,Number(bill.expected_energy_usd),0.01);
});
test('browser replay rejects unresolved DST labels unless explicitly allowed',()=>{
 const data={timestamps:['2026-03-08T02:45','2026-03-08T03:45'],kwh:[1,1]};
 assert.throws(()=>W.reprice(data,0.139822,D.holidays));
 const rows=W.reprice(data,0.139822,D.holidays,{allowUnresolvedDst:true});
 assert.ok(rows.find(r=>r.plan==='194').energy>0);
 const dst=W.reprice({timestamps:['2026-03-08T02:45'],kwh:[1]},0.139822,D.holidays,{allowUnresolvedDst:true});
 close(dst.find(r=>r.plan==='194').energy,W.price('2026-03-08T03:45','194',0.139822,D.holidays),1e-9);
});
test('perfect information is valuable only when the optimal action can change',()=>{
 const r=W.informationValue(0,200,.5,.25,50,1,0);
 close(r.expected,-25);close(r.evpi,0);
 const v=W.informationValue(0,400,.5,.25,50,1,0);
 close(v.expected,0);close(v.evpi,25);
 close(W.informationValue(400,500,.5,.25,50,1,0).evpi,0);
 assert.throws(()=>W.informationValue(500,400,.5,.25,50,1,0));
});
test('browser sensitivity agrees with the Python tariff replay',()=>{
 const grid=[0.10995316159250586,0.12275806451612903,0.12538071065989848,0.12540372670807454,0.12562248995983935,0.1266013071895425,0.13528125,0.1392,0.139822,0.13985576923076923,0.14456043956043954,0.15682539682539684,0.15986206896551725,0.16543478260869565,0.17940928270042195];
 const s=W.sensitivity(D.intervals,grid,D.holidays,{allowUnresolvedDst:true});
 assert.equal(s.control,'194');
 assert.equal(s.tariff_version,'2026.1');
 assert.equal(s.source_date,'2026-01-01');
 const base195=s.plans['195'].bySupply.find(r=>r.supply_usd_per_kwh===0.139822);
 const base180=s.plans['180'].bySupply.find(r=>r.supply_usd_per_kwh===0.139822);
 close(base195.annual_differential_usd,-12.712874466587891,1e-6);
 close(base180.annual_differential_usd,4.448563196090049,1e-6);
 assert.equal(base195.months_alternative_wins,8);
 assert.equal(base195.months_alternative_loses,4);
 assert.equal(base180.months_alternative_wins,6);
 assert.equal(base180.months_alternative_loses,6);
 close(s.plans['195'].break_even_supply_usd_per_kwh,-2.5666837834146348,1e-6);
 close(s.plans['180'].break_even_supply_usd_per_kwh,0.06942397956563615,1e-6);
 assert.equal(s.plans['195'].break_even_in_documented_range,false);
 assert.equal(s.plans['180'].break_even_in_documented_range,false);
 assert.equal(s.plans['195'].crossing_direction,'alternative_wins_above');
 assert.equal(s.plans['180'].crossing_direction,'alternative_wins_below');
 for(const plan of ['180','195']){
  const p=s.plans[plan];
  assert.equal(p.label,'eligibility-dependent');
  assert.equal(p.axis,'supply_usd_per_kwh');
  assert.ok(p.source.startsWith('https://'));
  assert.equal(p.threshold,p.break_even_supply_usd_per_kwh);
 }
 assert.throws(()=>W.sensitivity(D.intervals,[],D.holidays));
 assert.throws(()=>W.sensitivity(D.intervals,[-0.1],D.holidays));
});
