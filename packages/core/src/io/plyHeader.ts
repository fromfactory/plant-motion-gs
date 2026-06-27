import type { PlantBounds, Vec3Tuple } from "../types";

export interface PlyProperty {
  name: string;
  type: string;
  byteOffset: number;
}

export interface PlyHeader {
  format: "ascii" | "binary_little_endian" | "binary_big_endian";
  vertexCount: number;
  headerLength: number;
  vertexStride: number;
  properties: PlyProperty[];
}

const TYPE_BYTES: Record<string, number> = {
  char: 1,
  uchar: 1,
  int8: 1,
  uint8: 1,
  short: 2,
  ushort: 2,
  int16: 2,
  uint16: 2,
  int: 4,
  uint: 4,
  int32: 4,
  uint32: 4,
  float: 4,
  float32: 4,
  double: 8,
  float64: 8
};

export function parsePlyHeader(textOrBytes: string | Uint8Array): PlyHeader {
  const decoded = typeof textOrBytes === "string"
    ? textOrBytes
    : new TextDecoder().decode(textOrBytes.slice(0, Math.min(textOrBytes.byteLength, 64_000)));

  const endIndex = decoded.indexOf("end_header");
  if (endIndex < 0) throw new Error("PLY header does not contain end_header");

  const afterEnd = endIndex + "end_header".length;
  const nextLf = decoded.indexOf("\n", afterEnd);
  const headerText = decoded.slice(0, nextLf >= 0 ? nextLf : afterEnd);
  const headerLength = typeof textOrBytes === "string"
    ? headerText.length + (nextLf >= 0 ? 1 : 0)
    : new TextEncoder().encode(decoded.slice(0, nextLf >= 0 ? nextLf + 1 : afterEnd)).byteLength;
  const lines = headerText.split(/\r?\n/);

  let format: PlyHeader["format"] | undefined;
  let vertexCount = 0;
  let inVertex = false;
  let byteOffset = 0;
  const properties: PlyProperty[] = [];

  for (const line of lines) {
    const parts = line.trim().split(/\s+/);
    if (parts[0] === "format") {
      if (parts[1] !== "ascii" && parts[1] !== "binary_little_endian" && parts[1] !== "binary_big_endian") {
        throw new Error(`Unsupported PLY format: ${parts[1] ?? "unknown"}`);
      }
      format = parts[1];
    }

    if (parts[0] === "element") {
      inVertex = parts[1] === "vertex";
      if (inVertex) vertexCount = Number(parts[2]);
      continue;
    }

    if (inVertex && parts[0] === "property" && parts.length >= 3) {
      if (parts[1] === "list") continue;
      const type = parts[1]!;
      const name = parts[2]!;
      const bytes = TYPE_BYTES[type];
      if (!bytes) throw new Error(`Unsupported PLY property type: ${type}`);
      properties.push({ name, type, byteOffset });
      byteOffset += bytes;
    }
  }

  if (!format) throw new Error("PLY header does not specify a format");
  if (!vertexCount) throw new Error("PLY header does not specify vertex count");

  return { format, vertexCount, headerLength, vertexStride: byteOffset, properties };
}

export function readPlyPositions(bytes: Uint8Array): Float32Array {
  const header = parsePlyHeader(bytes);
  const xProp = header.properties.find((p) => p.name === "x");
  const yProp = header.properties.find((p) => p.name === "y");
  const zProp = header.properties.find((p) => p.name === "z");
  if (!xProp || !yProp || !zProp) throw new Error("PLY vertex does not contain x/y/z properties");

  const out = new Float32Array(header.vertexCount * 3);

  if (header.format === "ascii") {
    const body = new TextDecoder().decode(bytes.slice(header.headerLength));
    const lines = body.trim().split(/\r?\n/);
    const xIndex = header.properties.findIndex((p) => p.name === "x");
    const yIndex = header.properties.findIndex((p) => p.name === "y");
    const zIndex = header.properties.findIndex((p) => p.name === "z");
    for (let i = 0; i < header.vertexCount && i < lines.length; i++) {
      const parts = lines[i]!.trim().split(/\s+/);
      out[i * 3] = Number(parts[xIndex]);
      out[i * 3 + 1] = Number(parts[yIndex]);
      out[i * 3 + 2] = Number(parts[zIndex]);
    }
    return out;
  }

  const littleEndian = header.format === "binary_little_endian";
  const view = new DataView(bytes.buffer, bytes.byteOffset + header.headerLength, bytes.byteLength - header.headerLength);

  const readNumber = (offset: number, type: string): number => {
    switch (type) {
      case "float":
      case "float32": return view.getFloat32(offset, littleEndian);
      case "double":
      case "float64": return view.getFloat64(offset, littleEndian);
      case "char":
      case "int8": return view.getInt8(offset);
      case "uchar":
      case "uint8": return view.getUint8(offset);
      case "short":
      case "int16": return view.getInt16(offset, littleEndian);
      case "ushort":
      case "uint16": return view.getUint16(offset, littleEndian);
      case "int":
      case "int32": return view.getInt32(offset, littleEndian);
      case "uint":
      case "uint32": return view.getUint32(offset, littleEndian);
      default: throw new Error(`Unsupported numeric type: ${type}`);
    }
  };

  for (let i = 0; i < header.vertexCount; i++) {
    const base = i * header.vertexStride;
    out[i * 3] = readNumber(base + xProp.byteOffset, xProp.type);
    out[i * 3 + 1] = readNumber(base + yProp.byteOffset, yProp.type);
    out[i * 3 + 2] = readNumber(base + zProp.byteOffset, zProp.type);
  }

  return out;
}

export function computePositionBounds(positions: Float32Array): PlantBounds {
  if (positions.length < 3) throw new Error("No positions found");
  const min: Vec3Tuple = [Number.POSITIVE_INFINITY, Number.POSITIVE_INFINITY, Number.POSITIVE_INFINITY];
  const max: Vec3Tuple = [Number.NEGATIVE_INFINITY, Number.NEGATIVE_INFINITY, Number.NEGATIVE_INFINITY];

  for (let i = 0; i < positions.length; i += 3) {
    const x = positions[i]!;
    const y = positions[i + 1]!;
    const z = positions[i + 2]!;
    if (x < min[0]) min[0] = x;
    if (y < min[1]) min[1] = y;
    if (z < min[2]) min[2] = z;
    if (x > max[0]) max[0] = x;
    if (y > max[1]) max[1] = y;
    if (z > max[2]) max[2] = z;
  }

  return { min, max };
}
