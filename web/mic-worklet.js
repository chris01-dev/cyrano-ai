// Sends the microphone to the page as 16-bit blocks of 1536 samples (32 ms at 48 kHz).
class Mic extends AudioWorkletProcessor {
  constructor() { super(); this.block = new Int16Array(1536); this.n = 0; }
  process([input]) {
    const x = input[0];
    if (x) for (let i = 0; i < x.length; i++) {
      this.block[this.n++] = Math.max(-1, Math.min(1, x[i])) * 32767;
      if (this.n === this.block.length) { this.port.postMessage(this.block.slice().buffer); this.n = 0; }
    }
    return true;
  }
}
registerProcessor("mic", Mic);
