/**
 * Create a clean non-clinical synthetic phantom grayscale PNG for quick interactive testing.
 */
export function createSyntheticPhantomPng() {
  const width = 224;
  const height = 224;
  const rawRowLen = 1 + width * 3; // filter byte + RGB
  const raw = new Uint8Array(rawRowLen * height);

  for (let y = 0; y < height; y++) {
    const rowStart = y * rawRowLen;
    raw[rowStart] = 0; // filter None
    for (let x = 0; x < width; x++) {
      const nx = (x - width / 2) / (width / 2);
      const ny = (y - height / 2) / (height / 2);
      const leftLung = Math.exp(-((nx + 0.35) ** 2 / 0.12 + ny ** 2 / 0.32));
      const rightLung = Math.exp(-((nx - 0.35) ** 2 / 0.12 + ny ** 2 / 0.32));
      const spine = Math.exp(-(nx ** 2) / 0.015) * 0.45;
      const ribs = 0.07 * Math.sin(ny * 22);
      const val = Math.max(
        10,
        Math.min(240, Math.round(145 - (leftLung + rightLung) * 95 + (spine + ribs) * 70)),
      );
      const px = rowStart + 1 + x * 3;
      raw[px] = val;
      raw[px + 1] = val;
      raw[px + 2] = val;
    }
  }

  // Uncompressed stored zlib stream + minimal valid PNG chunks (IHDR, IDAT, IEND)
  const crcTable = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    crcTable[n] = c >>> 0;
  }
  const crc32 = (buf) => {
    let c = 0xffffffff;
    for (let i = 0; i < buf.length; i++) c = crcTable[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
    return (c ^ 0xffffffff) >>> 0;
  };
  const adler32 = (buf) => {
    let a = 1;
    let b = 0;
    for (let i = 0; i < buf.length; i++) {
      a = (a + buf[i]) % 65521;
      b = (b + a) % 65521;
    }
    return ((b << 16) | a) >>> 0;
  };
  const u32be = (v) => new Uint8Array([(v >>> 24) & 255, (v >>> 16) & 255, (v >>> 8) & 255, v & 255]);
  const makeChunk = (type, data) => {
    const out = new Uint8Array(8 + data.length + 4);
    out.set(u32be(data.length), 0);
    for (let i = 0; i < 4; i++) out[4 + i] = type.charCodeAt(i);
    out.set(data, 8);
    out.set(u32be(crc32(out.subarray(4, 8 + data.length))), 8 + data.length);
    return out;
  };

  // Stored zlib blocks (max 65535 bytes each)
  const blocks = [new Uint8Array([0x78, 0x01])];
  let offset = 0;
  while (offset < raw.length) {
    const chunkLen = Math.min(65535, raw.length - offset);
    const isFinal = offset + chunkLen >= raw.length ? 1 : 0;
    const hdr = new Uint8Array(5);
    hdr[0] = isFinal;
    hdr[1] = chunkLen & 0xff;
    hdr[2] = (chunkLen >>> 8) & 0xff;
    const nlen = (~chunkLen) & 0xffff;
    hdr[3] = nlen & 0xff;
    hdr[4] = (nlen >>> 8) & 0xff;
    blocks.push(hdr, raw.subarray(offset, offset + chunkLen));
    offset += chunkLen;
  }
  blocks.push(u32be(adler32(raw)));

  const zlibLen = blocks.reduce((s, b) => s + b.length, 0);
  const zlibData = new Uint8Array(zlibLen);
  let pos = 0;
  for (const b of blocks) {
    zlibData.set(b, pos);
    pos += b.length;
  }

  const ihdr = new Uint8Array(13);
  ihdr.set(u32be(width), 0);
  ihdr.set(u32be(height), 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 2; // RGB

  const sig = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
  const chunks = [sig, makeChunk("IHDR", ihdr), makeChunk("IDAT", zlibData), makeChunk("IEND", new Uint8Array(0))];
  const total = chunks.reduce((s, c) => s + c.length, 0);
  const png = new Uint8Array(total);
  let p = 0;
  for (const c of chunks) {
    png.set(c, p);
    p += c.length;
  }
  return new File([png], "synthetic_chest_phantom.png", { type: "image/png" });
}
