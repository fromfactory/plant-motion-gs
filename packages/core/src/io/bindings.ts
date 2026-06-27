import type { PackedSplatBindings } from "../types";

const MAGIC = "PMG1";
const HEADER_BYTES = 16;
const RECORD_BYTES = 32;

export interface BrowserSplatBindings extends PackedSplatBindings {
  semantic: Uint8Array;
  confidence: Float32Array;
}

export function parseBindingsBinary(buffer: ArrayBuffer): BrowserSplatBindings {
  if (buffer.byteLength < HEADER_BYTES) throw new Error("Binding file is too small");
  const bytes = new Uint8Array(buffer);
  const magic = String.fromCharCode(bytes[0]!, bytes[1]!, bytes[2]!, bytes[3]!);
  if (magic !== MAGIC) throw new Error(`Unsupported binding magic: ${magic}`);
  const view = new DataView(buffer);
  const count = view.getUint32(4, true);
  const recordBytes = view.getUint32(8, true);
  if (recordBytes !== RECORD_BYTES) throw new Error(`Unsupported binding record size: ${recordBytes}`);
  const expected = HEADER_BYTES + count * recordBytes;
  if (buffer.byteLength < expected) throw new Error(`Truncated binding file: ${buffer.byteLength} < ${expected}`);

  const organIds = new Uint32Array(count);
  const semantic = new Uint8Array(count);
  const local = new Float32Array(count * 3);
  const stiffness = new Float32Array(count);
  const phase = new Float32Array(count);
  const confidence = new Float32Array(count);

  for (let i = 0; i < count; i += 1) {
    const offset = HEADER_BYTES + i * recordBytes;
    // Preserve -1 in an unsigned array as 0xffffffff.
    organIds[i] = view.getInt32(offset, true) >>> 0;
    semantic[i] = view.getUint8(offset + 4);
    local[i * 3] = view.getFloat32(offset + 8, true);
    local[i * 3 + 1] = view.getFloat32(offset + 12, true);
    local[i * 3 + 2] = view.getFloat32(offset + 16, true);
    stiffness[i] = view.getFloat32(offset + 20, true);
    phase[i] = view.getFloat32(offset + 24, true);
    confidence[i] = view.getFloat32(offset + 28, true);
  }
  return { organIds, semantic, local, stiffness, phase, confidence, count };
}

export async function loadBindingsBinary(url: string): Promise<BrowserSplatBindings> {
  const cacheBusted = new URL(url, window.location.href);
  cacheBusted.searchParams.set("_asset", Date.now().toString());
  const response = await fetch(cacheBusted, { cache: "no-store" });
  if (!response.ok) throw new Error(`Failed to load bindings ${url}: ${response.status}`);
  return parseBindingsBinary(await response.arrayBuffer());
}
