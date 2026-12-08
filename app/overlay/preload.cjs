const { contextBridge, ipcRenderer } = require('electron');

contextBridge.exposeInMainWorld('overlay', {
  onState: cb => ipcRenderer.on('overlay', (_e, s) => cb(s)),
});
