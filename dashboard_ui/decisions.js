/* Pure, independently tested decision arithmetic shared by the interface. */
(function(root){
'use strict';
const sum=a=>a.reduce((x,y)=>x+y,0);
const finite=(x,name)=>{if(!Number.isFinite(x)||x<0)throw Error(name+' must be finite and nonnegative');return x;};
/* Versioned tariff rule schema (P10). This table mirrors
   src/wattwise/tariff_schedule.json, the single source of truth; the
   contract tests assert every cell against that file, so the two
   copies cannot drift apart. Change the schedule by adding a new
   versioned entry there, never by editing these numbers in place. */
const TARIFF_SCHEDULE={
 version:'2026.1',effectiveFrom:'2026-01-01',effectiveTo:null,servicePerDay:0.56,
 plans:{
  '194':{summer:{peak:[0.2217,1.9505],offpeak:[0.1093,0.83]},nonsummer:{peak:[0.1885,2.134],offpeak:[0.0929,0.83]}},
  '195':{summer:{night:[0.0452,0.6],peak:[0.2979,1.7419],offpeak:[0.1388,1]},nonsummer:{night:[0.045,0.6],peak:[0.244,1.9688],offpeak:[0.0929,1]}},
  '180':[0.1064,0.1348,250]
 },
 summerMonths:[6,7,8,9],peakStart:15,peakEnd:19,nightStart:22,nightEnd:6
};
function nthSunday(year,month,n){const first=new Date(Date.UTC(year,month-1,1)),offset=(7-first.getUTCDay())%7;return 1+offset+7*(n-1);}
function dstDate(year,month,n){return year+'-'+String(month).padStart(2,'0')+'-'+String(nthSunday(year,month,n)).padStart(2,'0');}
function validateTimestamp(ts,options){
 if(typeof ts!=='string')throw Error('Invalid timestamp '+ts);
 const m=/^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2})(?::(\d{2}))?$/.exec(ts);
 if(!m)throw Error('Invalid timestamp '+ts);
 const y=+m[1],mo=+m[2],d=+m[3],h=+m[4],mi=+m[5],s=m[6]?+m[6]:0;
 if(mo<1||mo>12||h>23||mi>59||s>59)throw Error('Invalid timestamp '+ts);
 const probe=new Date(Date.UTC(y,mo-1,d));
 if(probe.getUTCFullYear()!==y||probe.getUTCMonth()!==mo-1||probe.getUTCDate()!==d)throw Error('Invalid timestamp '+ts);
 if(!(options&&options.allowUnresolvedDst)){
  const date=ts.slice(0,10);
  if(date===dstDate(y,3,2)&&h===2)throw Error('Nonexistent local time '+ts+' (spring-forward hour in America/New_York)');
  if(date===dstDate(y,11,1)&&h===1)throw Error('Ambiguous local time '+ts+' (fall-back hour in America/New_York)');
 }
 return ts;
}
function scheduleVersion(ts){
 validateTimestamp(ts);
 return ts.slice(0,10)<TARIFF_SCHEDULE.effectiveFrom?null:TARIFF_SCHEDULE.version;
}
function peak(ts,holidays,options){validateTimestamp(ts,options);const d=new Date(ts.slice(0,10)+'T00:00:00Z'),h=Number(ts.slice(11,13));return d.getUTCDay()>0&&d.getUTCDay()<6&&h>=15&&h<19&&!holidays.includes(ts.slice(0,10));}
function price(ts,plan,supply,holidays,options){validateTimestamp(ts,options);finite(supply,'Supply price');if(plan!=='194'&&plan!=='195')throw Error('Unsupported time-of-day tariff');const m=Number(ts.slice(5,7)),h=Number(ts.slice(11,13)),summer=m>=6&&m<=9,p=peak(ts,holidays,options),season=summer?'summer':'nonsummer',cell=(bucket)=>TARIFF_SCHEDULE.plans[plan][season][bucket];if(plan==='194'){const c=p?cell('peak'):cell('offpeak');return c[0]+c[1]*supply;}if(h>=22||h<6){const c=cell('night');return c[0]+c[1]*supply;}const c=p?cell('peak'):cell('offpeak');return c[0]+c[1]*supply;}
function reprice(data,supply,holidays,options){finite(supply,'Supply price');const totals={'180':0,'194':0,'195':0},monthly={'180':Array(12).fill(0),'194':Array(12).fill(0),'195':Array(12).fill(0)},cumulative={};for(let i=0;i<data.timestamps.length;i++){const ts=data.timestamps[i];validateTimestamp(ts,options);const e=data.kwh[i];finite(e,'Interval energy');if(ts<'2025-10-01'||ts>='2026-10-01')continue;const key=ts.slice(0,7),m=Number(ts.slice(5,7)),mi=(Number(ts.slice(0,4))-2025)*12+m-10;const flat180=TARIFF_SCHEDULE.plans['180'],before=cumulative[key]||0,low=Math.min(e,Math.max(flat180[2]-before,0)),high=e-low,flat=(m>=6&&m<=9?low*flat180[0]+high*flat180[1]:e*flat180[0])+e*supply;cumulative[key]=before+e;for(const plan of ['180','194','195']){const cost=plan==='180'?flat:e*price(ts,plan,supply,holidays,options);totals[plan]+=cost;monthly[plan][mi]+=cost;}}return ['180','194','195'].map(plan=>({plan,energy:totals[plan],total:totals[plan]+365*.56,monthly:monthly[plan]}));}
function simulate(data,bill,fraction,watts,cap,holidays,options){if(fraction<0||fraction>1||!Number.isFinite(fraction))throw Error('Flexibility must be between zero and one');finite(watts,'Power reduction');finite(cap,'Load limit');if(cap===0)throw Error('Load limit must be positive');const rows=[];for(let i=0;i<data.timestamps.length;i++){const ts=data.timestamps[i];if(ts>=bill.period_start&&ts<bill.period_end)rows.push({ts,kwh:data.kwh[i],pk:peak(ts,holidays,options)});}if(!rows.length)throw Error('This bill has no meter observations');const modified=rows.map(r=>Math.max(0,r.kwh-watts/4000));let removed=sum(rows.map(r=>r.kwh))-sum(modified),requested=0,shifted=0,overloads=0;const days={};rows.forEach((r,i)=>{(days[r.ts.slice(0,10)]??=[]).push(i);if(modified[i]>cap/4+1e-9)overloads++;});for(const indexes of Object.values(days)){const sources=indexes.filter(i=>rows[i].pk),targets=indexes.filter(i=>!rows[i].pk);const wanted=sum(sources.map(i=>modified[i]))*fraction;requested+=wanted;const capacity=sum(targets.map(i=>Math.max(0,cap/4-modified[i])));const move=Math.min(wanted,capacity);if(!move)continue;const sourceTotal=sum(sources.map(i=>modified[i]));sources.forEach(i=>{modified[i]-=move*modified[i]/sourceTotal;});let left=move;/* Prefer later off-peak slots to avoid assuming travel backwards in time. */const ordered=targets.filter(i=>Number(rows[i].ts.slice(11,13))>=19).concat(targets.filter(i=>Number(rows[i].ts.slice(11,13))<15));for(const i of ordered){const add=Math.min(left,Math.max(0,cap/4-modified[i]));modified[i]+=add;left-=add;if(left<1e-10)break;}shifted+=move-left;}
const before=sum(rows.map(r=>r.kwh*(r.pk?bill.peak_price:bill.offpeak_price))),after=sum(rows.map((r,i)=>modified[i]*(r.pk?bill.peak_price:bill.offpeak_price))),usageFees=removed*(bill.mfc_rate+bill.der_rate),savings=before-after+usageFees;return{rows,modified,removed,shifted,requested,overloads,savings,energySavings:before-after,usageFees,totalKwhBefore:sum(rows.map(r=>r.kwh)),totalKwhAfter:sum(modified),scenarioBill:bill.bill_usd-savings};}
function schedule(date,power,duration,earliest,deadline,supply,holidays){if(!/^\d{4}-\d{2}-\d{2}$/.test(date))throw Error('Invalid date '+date);const probe=new Date(date+'T00:00:00Z');if(probe.toISOString().slice(0,10)!==date)throw Error('Invalid date '+date);finite(power,'Task power');finite(duration,'Duration');if(!power||duration<.25||duration>24||Math.abs(duration*4-Math.round(duration*4))>1e-8)throw Error('Use a positive power and duration in quarter-hour increments');if(earliest<0||deadline>24||deadline<=earliest||duration>deadline-earliest)throw Error('The task must fit between earliest start and deadline on the same day');const length=Math.round(duration*4),start=Math.ceil(earliest*4),end=Math.floor(deadline*4);let options=[];for(let slot=start;slot+length<=end;slot++){let cost=0;for(let q=slot;q<slot+length;q++){const hour=String(Math.floor(q/4)).padStart(2,'0'),min=String(q%4*15).padStart(2,'0');cost+=power/4*price(date+'T'+hour+':'+min,'194',supply,holidays);}options.push({slot,cost});}options.sort((a,b)=>a.cost-b.cost||a.slot-b.slot);if(!options.length)throw Error('No feasible start');return{best:options[0],earliest:options.find(r=>r.slot===start),energy:power*duration,length,options};}
function shapley(a,b){const keys=['Usage volume','Peak timing','Energy rates','Service and other items'],totals=Array(4).fill(0);function value(s){const q=(s[0]?b:a).kwh,t=s[1]?b:a,r=s[2]?b:a,f=s[3]?b:a,p=t.peak_kwh/t.kwh;return q*(p*r.peak_price+(1-p)*r.offpeak_price)+f.basic_usd+f.mfc_usd+f.der_usd+f.other_taxes_usd;}function visit(prefix,left){if(!left.length){const s=[0,0,0,0];let old=value(s);for(const k of prefix){s[k]=1;const now=value(s);totals[k]+=(now-old)/24;old=now;}return;}left.forEach(k=>visit([...prefix,k],left.filter(x=>x!==k)));}visit([],[0,1,2,3]);return{keys,values:totals};}
function matchIntervention(daily,weather,date){
 if(!weather.available)return{ready:false,message:'Matched analysis needs weather data.'};
 const t=Date.parse(date+'T00:00:00Z'),temps=Object.fromEntries(weather.dates.map((d,i)=>[d,weather.temperature_f[i]]));
 const valid=daily.filter(r=>r.quality==='complete'&&Number.isFinite(temps[r.date]));
 const before=valid.filter(r=>Date.parse(r.date)<t&&Date.parse(r.date)>=t-90*86400000);
 const after=valid.filter(r=>Date.parse(r.date)>=t&&Date.parse(r.date)<t+28*86400000);
 const weekday=d=>new Date(d+'T00:00:00Z').getUTCDay(),median=a=>{const b=[...a].sort((x,y)=>x-y),m=Math.floor(b.length/2);return b.length%2?b[m]:(b[m-1]+b[m])/2;};
 const matches=after.map(day=>{const candidates=before.filter(r=>weekday(r.date)===weekday(day.date)&&Math.abs(temps[r.date]-temps[day.date])<=5).sort((a,b)=>Math.abs(temps[a.date]-temps[day.date])-Math.abs(temps[b.date]-temps[day.date])).slice(0,4);return candidates.length>=3?{date:day.date,actual:day.kwh,expected:median(candidates.map(r=>r.kwh)),controls:candidates.map(r=>r.date)}:null;}).filter(Boolean);
 if(matches.length<14)return{ready:false,matched:matches.length,message:'Only '+matches.length+' post-change days have at least three earlier same-weekday controls within 5°F. Need 14 matched days; no adjusted saving is reported.'};
 const effects=matches.map(r=>r.expected-r.actual),mean=a=>sum(a)/a.length;let seed=7;
 const rand=()=>{seed=(seed*1664525+1013904223)>>>0;return seed/4294967296;},samples=[];
 for(let n=0;n<600;n++){let draw=[];while(draw.length<effects.length){const a=Math.floor(rand()*(effects.length-6));draw.push(...effects.slice(a,a+7));}samples.push(mean(draw.slice(0,effects.length)));}samples.sort((a,b)=>a-b);
 return{ready:true,matched:matches.length,post:after.length,effect:mean(effects),low:samples[60],high:samples[540],matches,
 note:'Controls are earlier days within 90 days, same weekday and within 5°F, at most four per day. Controls may be reused. The block band is conditional on the matches and does not include control-selection uncertainty. Household changes and other confounding remain; this is an observational estimate.'};
}
function sensitivity(data,supplyGrid,holidays,options){
 /* Interval-level rate sensitivity (P5), mirroring
    wattwise.tariff_sensitivity: the annual differential at every
    documented supply value, the exact break-even crossing, and the
    monthly negative-regret count, all from reprice. Alternative
    rates are eligibility-dependent; no figure is a promised saving
    or an actual household bill. */
 if(!Array.isArray(supplyGrid)||!supplyGrid.length)throw Error('Supply grid must be a non-empty array');
 supplyGrid.forEach(s=>finite(s,'Supply price'));
 const plans={};
 for(const plan of ['180','195']){
  const diffAt=s=>{const rows=reprice(data,s,holidays,options);return rows.find(r=>r.plan===plan).energy-rows.find(r=>r.plan==='194').energy;};
  const d0=diffAt(0),d1=diffAt(1),slope=d1-d0;
  const breakEven=slope===0?null:-d0/slope;
  const bySupply=supplyGrid.map(supply=>{
   const rows=reprice(data,supply,holidays,options);
   const alt=rows.find(r=>r.plan===plan),control=rows.find(r=>r.plan==='194');
   const monthly=alt.monthly.map((v,i)=>v-control.monthly[i]);
   return {supply_usd_per_kwh:supply,annual_control_usd:control.energy,annual_alternative_usd:alt.energy,
    annual_differential_usd:alt.energy-control.energy,
    months_alternative_wins:monthly.filter(d=>d<0).length,
    months_alternative_loses:monthly.filter(d=>d>0).length,monthly};
  });
  plans[plan]={label:'eligibility-dependent',bySupply,
   break_even_supply_usd_per_kwh:breakEven,
   break_even_in_documented_range:breakEven!==null&&breakEven>=supplyGrid[0]&&breakEven<=supplyGrid[supplyGrid.length-1],
   crossing_direction:breakEven===null?null:(slope<0?'alternative_wins_above':'alternative_wins_below'),
   axis:'supply_usd_per_kwh',source:'https://www.psegliny.com/aboutpseglongisland/ratesandtariffs/-/media/A0FDA80A6FE44A45973922422E86BD9E.ashx',
   source_date:'2026-01-01',tariff_version:TARIFF_SCHEDULE.version,threshold:breakEven};
 }
 return {control:'194',supply_grid_usd_per_kwh:supplyGrid,source:'https://www.psegliny.com/aboutpseglongisland/ratesandtariffs/-/media/A0FDA80A6FE44A45973922422E86BD9E.ashx',source_date:'2026-01-01',tariff_version:TARIFF_SCHEDULE.version,plans};
}
function informationValue(lowKwh,highKwh,pHigh,price,cost,years,discount=.04){
 [lowKwh,highKwh,price,cost,years,discount].forEach(v=>finite(v,'Decision input'));
 if(highKwh<lowKwh||pHigh<0||pHigh>1||!Number.isFinite(pHigh)||years<=0)throw Error('Require high saving at least low saving, a probability from 0 to 1, and a positive horizon');
 const annuity=discount===0?years:(1-Math.pow(1+discount,-years))/discount;
 const low=lowKwh*price*annuity-cost,high=highKwh*price*annuity-cost;
 const expected=(1-pHigh)*low+pHigh*high,bestNow=Math.max(0,expected);
 const perfect=(1-pHigh)*Math.max(0,low)+pHigh*Math.max(0,high);
 return{low,high,expected,bestNow,perfect,evpi:Math.max(0,perfect-bestNow),annuity,
        breakEven:high===low?null:-low/(high-low),action:expected>0?'Intervention':'No purchase'};
}
const api={sum,peak,price,reprice,sensitivity,simulate,schedule,shapley,matchIntervention,informationValue,validateTimestamp,scheduleVersion,tariffSchedule:TARIFF_SCHEDULE};if(typeof module!=='undefined'&&module.exports)module.exports=api;else root.WattWise=api;
})(typeof window==='undefined'?globalThis:window);
