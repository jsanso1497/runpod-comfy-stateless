import { app } from '../../scripts/app.js';
import { api } from '../../scripts/api.js';

app.registerExtension({
  name: 'KandinskyStudio.Utilities',
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (['KSLoadClip', 'KSExtractFrame'].includes(nodeData.name)) {
      const created = nodeType.prototype.onNodeCreated;
      nodeType.prototype.onNodeCreated = function () {
        const result = created?.apply(this, arguments);
        this.addWidget('button', 'Upload video', null, () => {
          const picker = document.createElement('input');
          picker.type = 'file';
          picker.accept = '.mp4,.mov,.mkv,.webm,.avi,.m4v,.mts,.ts';
          picker.onchange = async () => {
            const file = picker.files?.[0];
            if (!file) return;
            try {
              const data = new FormData();
              data.append('image', file, file.name);
              data.append('type', 'input');
              data.append('overwrite', 'false');
              const response = await api.fetchApi('/upload/image', { method: 'POST', body: data });
              if (!response.ok) throw new Error(`Upload failed (${response.status}).`);
              const saved = await response.json();
              const name = saved.subfolder ? `${saved.subfolder}/${saved.name}` : saved.name;
              const widget = this.widgets.find(w => w.name === 'video');
              widget.options.values = [...new Set([...(widget.options.values || []), name])];
              widget.value = name;
              widget.callback?.(name);
              app.graph.setDirtyCanvas(true, true);
            } catch (error) {
              window.alert(String(error));
            }
          };
          picker.click();
        }, { serialize: false });
        return result;
      };
    }
    if (['KSCompare', 'KSSaveVideo'].includes(nodeData.name)) {
      const executed = nodeType.prototype.onExecuted;
      nodeType.prototype.onExecuted = function (data) {
        executed?.apply(this, arguments);
        const path = data.ks_compare?.[0] || data.ks_video?.[0];
        if (!path || !path.startsWith('/files/output/')) return;
        this.ksOutputPath = path;
        if (!this.widgets?.some(w => w.name === 'Open saved result')) {
          this.addWidget('button', 'Open saved result', null,
            () => window.open(this.ksOutputPath, '_blank', 'noopener'), { serialize: false });
        }
      };
    }
  },
  async setup() {
    const button = document.createElement('button');
    button.textContent = 'Kandinsky guide';
    button.title = 'Open workspace guide, workflow downloads and results';
    Object.assign(button.style, { position: 'fixed', bottom: '12px', right: '14px', zIndex: '9999',
      padding: '9px 12px', borderRadius: '7px', background: '#243b4d', color: 'white',
      border: '1px solid #7294a8', cursor: 'pointer' });
    button.onclick = () => window.open('/studio/', '_blank', 'noopener');
    document.body.appendChild(button);
  }
});
