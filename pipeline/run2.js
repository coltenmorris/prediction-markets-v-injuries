window.KX2={phase:'start',listed:{},done:0,err:0,total:0,log:[],t0:Date.now()};
(async()=>{
const K=window.KX2, B='/trade-api/v2';
const db=await new Promise((res,rej)=>{const r=indexedDB.open('kx2',1);r.onupgradeneeded=()=>r.result.createObjectStore('kv');r.onsuccess=()=>res(r.result);r.onerror=()=>rej(r.error)});
const put=(k,v)=>new Promise(res=>{const t=db.transaction('kv','readwrite');t.objectStore('kv').put(v,k);t.oncomplete=()=>res()});
const get=k=>new Promise(res=>{const q=db.transaction('kv').objectStore('kv').get(k);q.onsuccess=()=>res(q.result)});
const keys=()=>new Promise(res=>{const q=db.transaction('kv').objectStore('kv').getAllKeys();q.onsuccess=()=>res(q.result)});
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
const J=async u=>{for(let i=0;i<10;i++){try{const r=await fetch(u); if(r.status===429){K.r429=(K.r429||0)+1;await sleep(800*(i+1));continue;} if(!r.ok) return {__err:r.status}; return await r.json();}catch(e){await sleep(1000*(i+1));}} return {__err:'fail'};};
const f=x=>x==null||x===''?null:+x;
const SER=['KXNFLGAME','KXNCAAFGAME','KXNCAAMBGAME','KXNBAGAME','KXNHLGAME','KXMLBGAME'];
// 1. listing (skip if already listed this run)
if(!(await get('listed'))){
 K.phase='list';
 for(const s of SER){ for(const h of [1,0]){ let cur='',pg=0,n=0; do{
   const u=h?`${B}/historical/markets?series_ticker=${s}&limit=1000`:`${B}/markets?series_ticker=${s}&status=settled&limit=1000`;
   const j=await J(u+(cur?'&cursor='+encodeURIComponent(cur):'')); if(j.__err){K.log.push('list '+s+' '+j.__err);break;}
   const ms=(j.markets||[]).map(m=>[m.ticker,m.event_ticker,m.yes_sub_title,m.result,m.occurrence_datetime||m.expected_expiration_time,m.open_time,m.close_time,f(m.volume_fp??m.volume),s,h,m.settlement_ts||null]);
   await put('M:'+s+':'+h+':'+pg,ms); pg++; n+=ms.length; cur=ms.length?j.cursor:'';
 }while(cur); K.listed[s+':'+h]=n; } }
 await put('listed',1);
}
// 2. jobs: one market per event, settled yes/no
K.phase='jobs';
const ks=(await keys()).filter(k=>k.startsWith('M:'));
const ev={};
for(const k of ks){ for(const m of await get(k)){ if((m[3]==='yes'||m[3]==='no') && !ev[m[1]]) ev[m[1]]=m; } }
const have=new Set((await keys()).filter(k=>k.startsWith('F:')).map(k=>k.slice(2)));
const jobs=Object.values(ev).filter(m=>!have.has(m[0])&&m[5]&&m[6]);
K.total=jobs.length; K.phase='candles';
const pack=(tk,cs)=>{ // hourly mid (tenths of a cent, -1 = none) and volume over the whole lifetime
  cs=cs.slice().sort((a,b)=>a.end_period_ts-b.end_period_ts); if(!cs.length) return {tk,t0:null,m:[],v:[]};
  const t0=cs[0].end_period_ts, t1=cs.at(-1).end_period_ts, n=Math.round((t1-t0)/3600)+1;
  const m=new Array(n).fill(-1), v=new Array(n).fill(0);
  for(const c of cs){ const i=Math.round((c.end_period_ts-t0)/3600); const P=c.price||{},Bd=c.yes_bid||{},A=c.yes_ask||{};
    const p=f(P.close_dollars??P.close),b=f(Bd.close_dollars??Bd.close),a=f(A.close_dollars??A.close),vol=f(c.volume_fp??c.volume)||0;
    let mid=null; if(b!=null&&a!=null&&b>0&&a<1&&a>=b&&a-b<=0.10) mid=(a+b)/2; else if(p!=null&&vol>0) mid=p;
    if(mid!=null) m[i]=Math.round(mid*1000); v[i]=Math.round(vol); }
  return {tk,t0,m,v};
};
const ts=s=>Math.floor(Date.parse(s)/1000);
let idx=0;
await Promise.all(Array.from({length:8},async()=>{ while(idx<jobs.length){ const m=jobs[idx++]; try{
  const st=ts(m[5])-3600, en=ts(m[6])+3600;
  const u=m[9]?`${B}/historical/markets/${m[0]}/candlesticks?start_ts=${st}&end_ts=${en}&period_interval=60`
              :`${B}/series/${m[8]}/markets/${m[0]}/candlesticks?start_ts=${st}&end_ts=${en}&period_interval=60`;
  const j=await J(u);
  if(j.__err||!j.candlesticks){K.err++; if(K.log.length<40)K.log.push(m[0]+' '+(j.__err||'nocandles')); continue;}
  await put('F:'+m[0],pack(m[0],j.candlesticks)); K.done++;
 }catch(e){K.err++; if(K.log.length<40)K.log.push('X '+e.message);} } }));
K.phase='done';
})().catch(e=>{window.KX2.phase='crash '+e.message});
'started'
