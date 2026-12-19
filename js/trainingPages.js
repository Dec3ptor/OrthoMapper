import {readScratch,writeScratch} from './scratch.js';

// Prepared training images are packed RGBA words, including the coverage mask.
// Each page is either in the byte-bounded LRU, backed by a temporary file, or
// reproducible from the original photo. No intermediate lossy image encoding.
export class TrainingPages {
  constructor(session, budget, diskLimit, io={read:readScratch,write:writeScratch}) {
    this.session=session;
    this.budget=budget;
    this.diskLimit=diskLimit;
    this.io=io;
    this.live=new Map();
    this.used=0;
    this.tail=Promise.resolve();
    this.stats={peak:0,written:0,reads:0,decodes:0,hits:0};
  }
  attach(view,index,decode) {
    const bytes=view.cam.w*view.cam.h*4, name='view-'+index;
    let stored=false;
    const request=async()=>{
      if(view.img) {
        this.live.delete(view);
        this.live.set(view,bytes);
        this.stats.hits++;
        return;
      }
      // Evict BEFORE decoding. A single oversized image is the minimum working set.
      while(this.used+bytes>this.budget && this.live.size) {
        const [old,len]=this.live.entries().next().value;
        old.img=null;
        this.live.delete(old);
        this.used-=len;
      }
      if(stored) {
        try {
          const data=await this.io.read(this.session,name);
          if(data.byteLength!==bytes)throw Error('Incomplete photo page');
          view.img=new Uint32Array(data.buffer,data.byteOffset,bytes/4);
          this.stats.reads++;
        } catch {stored=false;}
      }
      if(!view.img) {
        const img=await decode();
        if(!(img instanceof Uint32Array)||img.byteLength!==bytes)throw Error('Invalid prepared training photo');
        this.stats.decodes++;
        if(this.session && this.stats.written+bytes<=this.diskLimit) {
          try { stored=await this.io.write(this.session,name,img); } catch { stored=false; }
          if(stored)this.stats.written+=bytes;
          else this.diskLimit=0; // unsupported storage or quota exhausted
        }
        view.img=img;
      }
      this.live.set(view,bytes);
      this.used+=bytes;
      this.stats.peak=Math.max(this.stats.peak,this.used);
    };
    // Serialize decode and eviction. A second request for a prefetched page
    // queues behind the first and promotes it to most recently used.
    view.prefetch=false; // one large view can consume the entire cache
    view.load=()=>{
      const job=this.tail.then(request);
      this.tail=job.catch(()=>{});
      return job;
    };
  }
  async release() {
    await this.tail;
    for(const view of this.live.keys())view.img=null;
    this.live.clear();this.used=0;
  }
}

export async function pageAllowance() {
  try {
    const {quota,usage}=await navigator.storage.estimate();
    return Math.max(0,Math.min(1024**3,Math.floor((quota-usage)/4)))||0;
  } catch {return 0;}
}
