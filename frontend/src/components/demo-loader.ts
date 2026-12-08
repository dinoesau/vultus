import type { Result } from "./compare-client.ts";

// Por qué módulo propio y no fetch inline en index.astro: las rutas demo,
// el parse y los nombres de archivo viven en un solo sitio testeable sin
// DOM. index.astro solo cablea inputs + previews + botón (ver plan-122).

// Sin Magic Strings para rutas: un solo objeto con los paths del seam demo.
// Espejo de `frontend/public/demo/README.md`; no renombrar sin mover assets.
export const DEMO_PATHS = {
  a: "/demo/obama-a.jpg",
  b: "/demo/obama-b.jpg",
} as const;

export type DemoPaths = { readonly a: string; readonly b: string };
export type DemoSlot = "a" | "b";

export type DemoMime = "image/jpeg" | "image/png";

// Magics espejo de backend/domain.py JPEG_MAGIC/PNG_MAGIC. El MIME se
// olfatea por contenido, nunca por `Blob.type` (viene del Content-Type del
// host y miente: `""`, `image/jpg`, `application/octet-stream` son reales).
// El gateway revalida de todos modos; aquí solo se filtra basura temprano.
const JPEG_MAGIC = [0xff, 0xd8, 0xff] as const;
const PNG_MAGIC = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a] as const;

// Brand local de un solo mint (ver mintDemoImageUnchecked). El `__brand`
// impide pasar un Blob crudo donde se exige DemoImage (ver test negativo
// con @ts-expect-error en demo-loader.test.ts).
type Brand<T, Name extends string> = T & { readonly __brand: Name };
export type DemoImage = Brand<Blob, "DemoImage">;

// Single mint site en este módulo: la aserción vive solo aquí,
// se revisa como sudo. Todo path smart-constructor la usa.
function mintDemoImageUnchecked(value: Blob): DemoImage {
  return value as DemoImage;
}

export function demoImageToBlob(image: DemoImage): Blob {
  return image;
}

export type DemoImageError = {
  readonly kind: "InvalidDemoBlob";
  readonly reason: "empty" | "type" | "magic";
};

function hasPrefix(bytes: Uint8Array, magic: readonly number[]): boolean {
  if (bytes.length < magic.length) return false;
  return magic.every((byte, i) => bytes[i] === byte);
}

/**
 * Olfatea el MIME por magic, nunca por `Blob.type`. Total, nunca lanza.
 * `null` = bytes que no son JPEG ni PNG.
 */
export async function sniffDemoMime(raw: Blob): Promise<DemoMime | null> {
  let head: Uint8Array;
  try {
    head = new Uint8Array(await raw.slice(0, 8).arrayBuffer());
  } catch {
    return null;
  }
  if (hasPrefix(head, JPEG_MAGIC)) return "image/jpeg";
  if (hasPrefix(head, PNG_MAGIC)) return "image/png";
  return null;
}

/** Parse-once del blob demo a DemoImage probada. Total, nunca lanza. */
export async function parseDemoBlob(raw: unknown): Promise<Result<DemoImage, DemoImageError>> {
  if (!(raw instanceof Blob)) {
    return { ok: false, error: { kind: "InvalidDemoBlob", reason: "type" } };
  }
  if (raw.size === 0) {
    return { ok: false, error: { kind: "InvalidDemoBlob", reason: "empty" } };
  }
  const mime = await sniffDemoMime(raw);
  if (mime === null) {
    return { ok: false, error: { kind: "InvalidDemoBlob", reason: "magic" } };
  }
  return { ok: true, value: mintDemoImageUnchecked(raw) };
}

export type DemoPair = { readonly a: DemoImage; readonly b: DemoImage };

export type DemoLoadError = {
  readonly kind: "DemoLoadFailed";
  readonly which: DemoSlot;
  readonly detail: "network" | "status" | "blob-transport" | "blob-invalid";
  readonly status?: number;
};

// Fuente única del mensaje visible ante fallo demo. El loader
// clasifica el Err; la presentación lo pinta sin ramificar por detail/slot.
export const DEMO_LOAD_ERROR_MESSAGE = "Could not load demo. Try again" as const;

export type DemoDomError = { readonly kind: "DemoDomError" };

export type DemoPresentableError = DemoLoadError | DemoImageError | DemoDomError | DemoResultLoadError;

/**
 * Mapper total del Err demo al mensaje visible. Un solo literal para los
 * 4 details + blob-invalid + DOM, así el e2e y la UI no duplican strings.
 * Nunca lanza.
 */
export function demoLoadErrorMessage(_err: DemoPresentableError): typeof DEMO_LOAD_ERROR_MESSAGE {
  void _err;
  return DEMO_LOAD_ERROR_MESSAGE;
}

export interface DemoLoadOptions {
  readonly fetchImpl?: typeof fetch;
  readonly signal?: AbortSignal;
}

async function loadOne(
  which: DemoSlot,
  url: string,
  options: DemoLoadOptions,
): Promise<Result<DemoImage, DemoLoadError>> {
  const fetchImpl = options.fetchImpl ?? fetch;
  let res: Response;
  try {
    res = await fetchImpl(url, { signal: options.signal });
  } catch {
    return { ok: false, error: { kind: "DemoLoadFailed", which, detail: "network" } };
  }
  if (!res.ok) {
    return {
      ok: false,
      error: { kind: "DemoLoadFailed", which, detail: "status", status: res.status },
    };
  }
  let blob: Blob;
  try {
    blob = await res.blob();
  } catch {
    return { ok: false, error: { kind: "DemoLoadFailed", which, detail: "blob-transport" } };
  }
  const parsed = await parseDemoBlob(blob);
  if (!parsed.ok) {
    return { ok: false, error: { kind: "DemoLoadFailed", which, detail: "blob-invalid" } };
  }
  return parsed;
}

/**
 * Carga el par demo en paralelo. Railway total: el par llega probado o
 * llega un único Err clasificado por slot. Prioridad documentada: ante
 * doble fallo gana el slot `a` (el primero que se pide). Nunca lanza.
 * El pintado del Err vive en `index.astro` vía `demoLoadErrorMessage`;
 * aquí solo se clasifica y se expone el literal único.
 */
export async function loadDemoBlobs(
  paths: DemoPaths,
  options: DemoLoadOptions = {},
): Promise<Result<DemoPair, DemoLoadError>> {
  const [a, b] = await Promise.all([
    loadOne("a", paths.a, options),
    loadOne("b", paths.b, options),
  ]);
  if (!a.ok) return a;
  if (!b.ok) return b;
  return { ok: true, value: { a: a.value, b: b.value } };
}

export type DemoFiles = { readonly fileA: File; readonly fileB: File };

/** Nombre del archivo por slot y MIME real: extensión y bytes coinciden. */
export function demoFileName(which: DemoSlot, mime: DemoMime): string {
  const ext = mime === "image/png" ? "png" : "jpg";
  return `demo-obama-${which}.${ext}`;
}

/**
 * DemoImages probadas a Files listos para DataTransfer + FormData. Total:
 * el MIME se re-olfatea del contenido (el `Blob.type` no es confiable) y el
 * nombre acompaña al MIME. El `null` es inalcanzable para DemoImage (el
 * brand solo nace en parseDemoBlob con magic válido) pero se propaga como
 * Err en vez de fallback muerto o throw.
 */
export async function blobsToFiles(
  a: DemoImage,
  b: DemoImage,
): Promise<Result<DemoFiles, DemoImageError>> {
  const [mimeA, mimeB] = await Promise.all([
    sniffDemoMime(demoImageToBlob(a)),
    sniffDemoMime(demoImageToBlob(b)),
  ]);
  if (mimeA === null || mimeB === null) {
    return { ok: false, error: { kind: "InvalidDemoBlob", reason: "magic" } };
  }
  const blobA = demoImageToBlob(a);
  const blobB = demoImageToBlob(b);
  return {
    ok: true,
    value: {
      fileA: new File([blobA], demoFileName("a", mimeA), { type: mimeA }),
      fileB: new File([blobB], demoFileName("b", mimeB), { type: mimeB }),
    },
  };
}

// Resultado demo pre-ejecutado (#193): las 8 piezas reales del assemble CPU
// servidas como estáticos, sin job ni TTL. Mismo railway total que el par
// de imágenes: magic por contenido, nunca por `Blob.type` ni Content-Type
// del host; el presentador mapea al literal único ya existente.
export const DEMO_RESULT_PATHS = {
  uvA: "/demo/result-demo/demo-uv-a.png",
  uvB: "/demo/result-demo/demo-uv-b.png",
  meshA: "/demo/result-demo/demo-mesh-a.glb",
  meshB: "/demo/result-demo/demo-mesh-b.glb",
  pbrA: "/demo/result-demo/demo-pbr-a.png",
  pbrB: "/demo/result-demo/demo-pbr-b.png",
  renderA: "/demo/result-demo/demo-render-a.png",
  renderB: "/demo/result-demo/demo-render-b.png",
} as const;

export type DemoResultPaths = typeof DEMO_RESULT_PATHS;

export type DemoResultPiece =
  | "uvA"
  | "uvB"
  | "meshA"
  | "meshB"
  | "pbrA"
  | "pbrB"
  | "renderA"
  | "renderB";

export interface DemoResultBlobs {
  readonly uvA: Blob;
  readonly uvB: Blob;
  readonly meshA: Blob;
  readonly meshB: Blob;
  readonly pbrA: Blob;
  readonly pbrB: Blob;
  readonly renderA: Blob;
  readonly renderB: Blob;
}

export type DemoResultLoadError = {
  readonly kind: "DemoResultLoadFailed";
  readonly piece: DemoResultPiece;
  readonly detail: "network" | "status" | "blob-transport" | "blob-invalid";
  readonly status?: number;
};

// Orden canónico de las piezas (espejo del zip-8): ante doble fallo gana
// la primera en este orden, igual que el slot `a` gana en loadDemoBlobs.
const DEMO_RESULT_ORDER: readonly DemoResultPiece[] = [
  "uvA",
  "uvB",
  "meshA",
  "meshB",
  "pbrA",
  "pbrB",
  "renderA",
  "renderB",
];

const GLTF_MAGIC = [0x67, 0x6c, 0x54, 0x46] as const;
const GLB_VERSION = 2;

function hasPrefixU8(bytes: Uint8Array, magic: readonly number[]): boolean {
  if (bytes.length < magic.length) return false;
  return magic.every((byte, i) => bytes[i] === byte);
}

async function headBytes(raw: Blob, n: number): Promise<Uint8Array | null> {
  try {
    return new Uint8Array(await raw.slice(0, n).arrayBuffer());
  } catch {
    return null;
  }
}

/** Valida un PNG de resultado por magic. Total, nunca lanza. */
export async function isResultPng(raw: Blob): Promise<boolean> {
  if (raw.size === 0) return false;
  const head = await headBytes(raw, 8);
  if (head === null) return false;
  return hasPrefixU8(head, PNG_MAGIC);
}

/** Valida un GLB de resultado por magic glTF + versión 2 + total exacto. Total, nunca lanza. */
export async function isResultGlb(raw: Blob): Promise<boolean> {
  if (raw.size === 0) return false;
  const head = await headBytes(raw, 12);
  if (head === null || head.length < 12) return false;
  if (!hasPrefixU8(head, GLTF_MAGIC)) return false;
  const view = new DataView(head.buffer, head.byteOffset, head.byteLength);
  if (view.getUint32(4, true) !== GLB_VERSION) return false;
  return view.getUint32(8, true) === raw.size;
}

async function loadOneResult(
  piece: DemoResultPiece,
  url: string,
  options: DemoLoadOptions,
): Promise<Result<Blob, DemoResultLoadError>> {
  const fetchImpl = options.fetchImpl ?? fetch;
  let res: Response;
  try {
    res = await fetchImpl(url, { signal: options.signal });
    if (!res || typeof res.ok !== "boolean") {
      return { ok: false, error: { kind: "DemoResultLoadFailed", piece, detail: "network" } };
    }
  } catch {
    return { ok: false, error: { kind: "DemoResultLoadFailed", piece, detail: "network" } };
  }
  if (!res.ok) {
    return {
      ok: false,
      error: { kind: "DemoResultLoadFailed", piece, detail: "status", status: res.status },
    };
  }
  let blob: Blob;
  try {
    blob = await res.blob();
  } catch {
    return { ok: false, error: { kind: "DemoResultLoadFailed", piece, detail: "blob-transport" } };
  }
  if (!(blob instanceof Blob)) {
    return { ok: false, error: { kind: "DemoResultLoadFailed", piece, detail: "blob-invalid" } };
  }
  const valid = piece === "meshA" || piece === "meshB" ? await isResultGlb(blob) : await isResultPng(blob);
  if (!valid) {
    return { ok: false, error: { kind: "DemoResultLoadFailed", piece, detail: "blob-invalid" } };
  }
  return { ok: true, value: blob };
}

/**
 * Carga el resultado demo estático en paralelo. Railway total: las 8 piezas
 * llegan probadas (magic glTF v2 + total exacto, magic PNG) o llega un único
 * Err clasificado por pieza. Nunca lanza.
 */
export async function loadDemoResult(
  paths: DemoResultPaths,
  options: DemoLoadOptions = {},
): Promise<Result<DemoResultBlobs, DemoResultLoadError>> {
  const found = await Promise.all(
    DEMO_RESULT_ORDER.map((piece) => loadOneResult(piece, paths[piece], options)),
  );
  for (let i = 0; i < DEMO_RESULT_ORDER.length; i += 1) {
    const parsed = found[i];
    if (parsed !== undefined && !parsed.ok) return parsed;
  }
  const [uvA, uvB, meshA, meshB, pbrA, pbrB, renderA, renderB] = found;
  if (
    uvA === undefined ||
    uvB === undefined ||
    meshA === undefined ||
    meshB === undefined ||
    pbrA === undefined ||
    pbrB === undefined ||
    renderA === undefined ||
    renderB === undefined ||
    !uvA.ok ||
    !uvB.ok ||
    !meshA.ok ||
    !meshB.ok ||
    !pbrA.ok ||
    !pbrB.ok ||
    !renderA.ok ||
    !renderB.ok
  ) {
    return { ok: false, error: { kind: "DemoResultLoadFailed", piece: "uvA", detail: "network" } };
  }
  return {
    ok: true,
    value: {
      uvA: uvA.value,
      uvB: uvB.value,
      meshA: meshA.value,
      meshB: meshB.value,
      pbrA: pbrA.value,
      pbrB: pbrB.value,
      renderA: renderA.value,
      renderB: renderB.value,
    },
  };
}
