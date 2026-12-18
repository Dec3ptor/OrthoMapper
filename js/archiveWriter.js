// Safari versions with worker-only synchronous access to private files.
// The caller waits for each acknowledgement before sending the next chunk.
let handle;
self.onmessage = async ({data}) => {
  try {
    if (data.name) {
      const root = await navigator.storage.getDirectory();
      const dir = await root.getDirectoryHandle('om-save-temp');
      const file = await dir.getFileHandle(data.name);
      handle = await file.createSyncAccessHandle();
      handle.truncate(0);
    } else if (data.close) {
      handle.flush();
      handle.close();
      handle = null;
    } else {
      const bytes = new Uint8Array(data);
      for (let pos = 0; pos < bytes.length;) {
        const count = handle.write(bytes.subarray(pos));
        if (!count) throw Error('Device storage is full');
        pos += count;
      }
    }
    self.postMessage(null);
  } catch (err) {
    try { handle?.close(); } catch {}
    self.postMessage(String(err));
  }
};
