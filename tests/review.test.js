import {test} from 'node:test';
import assert from 'node:assert/strict';
import {snapshot,differences} from '../js/review.js';
import {located,streamCompact} from '../js/compact.js';
import {writeDotSplat} from '../js/splatfile.js';

test('compare aligned surveys in the same reference frame, omitting isolated points',()=>{
  const project={ds:{frame:{lat0:-37,lon0:176,h0:20}},recon:{points:{
    n:4,xyz:[1,2,3,2,2,3,3,2,3,8,9,0],nobs:[2,2,4,3]
  }}};
  const a=snapshot(project);
  assert.equal(a.cells[0][4],2);
  project.ds.frame.h0=21;
  const b=snapshot(project,a);
  assert.deepEqual(differences(b,a),[{cell:b.cells[0],delta:1}]);
  assert.throws(()=>snapshot({}),/Place/);
});

test('compact copy retains ENU positions and decodes across chunk boundaries',async()=>{
  const n=32769, S=new Float32Array(16*n);
  S.set([10,20,30,5,0,0,0,0,1]);
  const blob=writeDotSplat(S,n);
  const raw=await located(blob,[-37,176,5]);
  assert.deepEqual([...raw.S.slice(0,3)],[10,20,30]);
  const steps=[];
  const data=await streamCompact(blob,(_,i)=>steps.push(i));
  assert.equal(data.n,n);
  assert.deepEqual(steps,[32768,n]);
  await assert.rejects(located(blob,[91,0,0]),/origin/);
  await assert.rejects(streamCompact(blob.slice(1)),/Invalid/);
});
