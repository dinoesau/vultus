// Nucleo funcional del visor estudio blanco: fondo + 3 luces + PBR.
// Sin import de three.js aqui: el shell Astro mapea estos valores a THREE.
// Todo parseo en el borde retorna Result; el core nunca lanza por input esperado.

export type Result<T, E> =
  | { readonly ok: true; readonly value: T }
  | { readonly ok: false; readonly error: E };

type Brand<T, Name extends string> = T & { readonly __brand: Name };
export type StudioBackground = Brand<number, "StudioBackground">;

// Blanco estudio: el unico fondo aceptado tras el corte del panel oscuro.
export const STUDIO_BACKGROUND_HEX = 0xffffff as const;
export const STUDIO_CANVAS_WIDTH = 480 as const;
export const STUDIO_CANVAS_HEIGHT = 360 as const;
export const STUDIO_CAMERA_FOV = 35 as const;

export type StudioLightKind = "key" | "fill" | "rim";

export interface StudioLight {
  readonly kind: StudioLightKind;
  readonly colorHex: number;
  readonly intensity: number;
  readonly position: readonly [number, number, number];
}

// Trio canonico: clave calida frontal, relleno lateral y recorte trasero.
// Intensidades en (0, 3]: volumen visible sin quemar la piel.
export const STUDIO_LIGHTS: readonly StudioLight[] = [
  { kind: "key", colorHex: 0xffffff, intensity: 0.85, position: [2, 3, 4] },
  { kind: "fill", colorHex: 0xfff2e6, intensity: 0.35, position: [-3, 1, 2] },
  { kind: "rim", colorHex: 0xffffff, intensity: 0.45, position: [0, 2, -4] },
] as const;

// Piel PBR real: solo albedo + rugosidad, sin emisivo ni metal invertido.
// Con mapa albedo el color debe ser blanco para no tintar; sin mapa, tono piel.
export const SKIN_MATERIAL = {
  colorHex: 0xd9a27a,
  roughness: 0.55,
  metalness: 0,
} as const;

export type LightProbeName = "chrome" | "graphite";

export interface LightProbe {
  readonly name: LightProbeName;
  readonly metalness: number;
  readonly roughness: number;
  readonly radius: number;
  readonly position: readonly [number, number, number];
}

// Sondas de luz estilo paper FFHQ-UV: esferas que reflejan el estudio
// junto al busto (son del visor, nunca del zip). Cromo espejo a la
// derecha, grafito satinado a la izquierda; el entorno (RoomEnvironment)
// lo monta el shell Astro, aqui solo datos + validacion.
export const LIGHT_PROBES: readonly LightProbe[] = [
  { name: "chrome", metalness: 1, roughness: 0.06, radius: 0.18, position: [1.55, -0.45, 0.4] },
  { name: "graphite", metalness: 0.9, roughness: 0.35, radius: 0.14, position: [-1.65, -0.55, 0.2] },
] as const;

// Blanco sin tinte cuando hay mapa: el albedo manda, el color no multiplica.
export const PBR_MAP_TINT_FREE_HEX = 0xffffff as const;

/** Color de piel resuelto: blanco con mapa, tono piel sin mapa. Total, sin throw. */
export function resolveSkinColorHex(hasMap: boolean): number {
  return hasMap ? PBR_MAP_TINT_FREE_HEX : SKIN_MATERIAL.colorHex;
}

export type StudioConfigError =
  | { readonly kind: "InvalidBackground" }
  | { readonly kind: "InvalidLightCount"; readonly received: number }
  | { readonly kind: "InvalidIntensity"; readonly light: StudioLightKind }
  | { readonly kind: "InvalidPosition"; readonly light: StudioLightKind }
  | { readonly kind: "InvalidProbeCount"; readonly received: number }
  | { readonly kind: "InvalidProbeMetal"; readonly probe: LightProbeName }
  | { readonly kind: "InvalidProbeShape"; readonly probe: LightProbeName };

function assertNever(value: never, message = "Unhandled case"): never {
  throw new Error(`${message}: ${JSON.stringify(value)}`);
}

/** Parse-once del fondo: solo el blanco estudio es valido. */
export function parseStudioBackground(raw: unknown): Result<StudioBackground, StudioConfigError> {
  if (typeof raw !== "number" || !Number.isInteger(raw)) {
    return { ok: false, error: { kind: "InvalidBackground" } };
  }
  if (raw !== STUDIO_BACKGROUND_HEX) {
    return { ok: false, error: { kind: "InvalidBackground" } };
  }
  return { ok: true, value: raw as StudioBackground };
}

/** El trio canonico, sin alocacion por llamada: la referencia const. */
export function buildStudioLights(): readonly StudioLight[] {
  return STUDIO_LIGHTS;
}

/** Chequeo total del trio: conteo exacto e intensidades sanas. */
export function checkStudioLights(
  lights: readonly StudioLight[],
): Result<readonly StudioLight[], StudioConfigError> {
  if (lights.length !== 3) {
    return { ok: false, error: { kind: "InvalidLightCount", received: lights.length } };
  }
  const kinds: readonly string[] = lights.map((l) => l.kind);
  if (kinds[0] !== "key" || kinds[1] !== "fill" || kinds[2] !== "rim") {
    return { ok: false, error: { kind: "InvalidLightCount", received: lights.length } };
  }
  for (const light of lights) {
    if (!Number.isFinite(light.intensity) || light.intensity <= 0 || light.intensity > 3) {
      return { ok: false, error: { kind: "InvalidIntensity", light: light.kind } };
    }
    for (const axis of light.position) {
      if (!Number.isFinite(axis)) {
        return { ok: false, error: { kind: "InvalidPosition", light: light.kind } };
      }
    }
  }
  return { ok: true, value: lights };
}

export type ViewerFaceStatus = "idle" | "loading" | "ready" | "invalid" | "unavailable" | "cancelled";

export type ViewerStatusError = { readonly kind: "UnknownStatus" };

/** Parse-once del estado del visor: vocabulario cerrado, sin `as`. */
export function parseViewerStatus(raw: unknown): Result<ViewerFaceStatus, ViewerStatusError> {
  if (typeof raw !== "string") return { ok: false, error: { kind: "UnknownStatus" } };
  switch (raw) {
    case "idle":
    case "loading":
    case "ready":
    case "invalid":
    case "unavailable":
    case "cancelled":
      return { ok: true, value: raw };
    default:
      return { ok: false, error: { kind: "UnknownStatus" } };
  }
}

/** Mensaje humano por estado; exhaustivo via assertNever. */
export function viewerStatusMessage(status: ViewerFaceStatus): string {
  switch (status) {
    case "idle":
      return "visor 3D listo (neutro, sin resultado)";
    case "loading":
      return "cargando cara real (GLB)...";
    case "ready":
      return "cara real lista: meshes A+B cargados en visor (GLB parseado + PBR).";
    case "invalid":
      return "GLB invalido: no se pudo parsear (revisa el zip).";
    case "unavailable":
      return "visor no disponible (WebGL): el GLB es válido pero el contexto 3D falló.";
    case "cancelled":
      return "carga cancelada: se limpió el visor a mitad de carga (el zip está bien).";
    default:
      return assertNever(status);
  }
}

// S5 (story-178): taxonomia total de fallos del visor por fase. El catch
// unico que lo etiquetaba todo como invalid era Error Hiding: el usuario
// leia "revisa el zip" con el zip sano. Cada variante mapea a un estado
// distinto via viewerErrorStatus; StaleLoad es silencio (gen vieja ignorada).
export type ViewerFace = "A" | "B";

export type ViewerWebglPhase = "renderer" | "probes" | "render";

export type ViewerLoadError =
  | {
      readonly kind: "ParseError";
      readonly face: ViewerFace;
      readonly phase: "parse";
      readonly name: string;
      readonly message: string;
    }
  | {
      readonly kind: "WebGLError";
      readonly face: ViewerFace;
      readonly phase: ViewerWebglPhase;
      readonly name: string;
      readonly message: string;
    }
  | { readonly kind: "CancelledError" }
  | { readonly kind: "StaleLoad" };

export interface ErrorCause {
  readonly name: string;
  readonly message: string;
}

/** Causa total de un throw: nunca lanza, ni con Symbol ni con null. */
export function describeErrorCause(err: unknown): ErrorCause {
  if (err instanceof Error) {
    return {
      name: err.name === "" ? "Error" : err.name,
      message: err.message === "" ? "(sin mensaje)" : err.message,
    };
  }
  if (typeof err === "string") return { name: "Error", message: err };
  try {
    return { name: "Error", message: String(err) };
  } catch {
    return { name: "Error", message: "(causa no serializable)" };
  }
}

/** Invalid con causa: solo el parse fallido menciona el zip. */
export function viewerParseErrorMessage(face: ViewerFace, cause: ErrorCause): string {
  return (
    `GLB invalido: no se pudo parsear cara ${face} ` +
    `en fase parse (${cause.name}: ${cause.message}) (revisa el zip).`
  );
}

/** WebGL roto con GLB parseado: nunca dice invalido ni mienta el zip. */
export function viewerWebglErrorMessage(
  face: ViewerFace,
  phase: ViewerWebglPhase,
  cause: ErrorCause,
): string {
  return (
    `visor no disponible (WebGL): fallo cara ${face} ` +
    `en fase ${phase} (${cause.name}: ${cause.message}). El GLB es válido.`
  );
}

/** Cancelacion por clear a mitad de carga: espejo del estado cancelled. */
export function viewerCancelledMessage(): string {
  return viewerStatusMessage("cancelled");
}

/** Detail malformado del evento `vultus:meshes` (wiring, no bytes): que campo
 *  fallo, que llego y con que gen. Nunca culpa al zip-8 (esta exonerado) ni
 *  dice "GLB invalido": el GLB ni se llego a parsear. Total, nunca lanza. */
export interface InvalidViewerDetail {
  readonly field: string;
  readonly received: string;
  readonly gen: number | null;
}

export function describeReceivedKind(raw: unknown): string {
  if (raw === null) return "null";
  if (raw === undefined) return "undefined";
  if (typeof raw === "string") return "string";
  if (typeof raw === "number") return "number";
  if (typeof raw === "boolean") return "boolean";
  try {
    if (typeof Symbol === "function" && typeof raw === "symbol") return "symbol";
  } catch {
    return "desconocido";
  }
  try {
    if (Array.isArray(raw)) return "array";
    if (typeof Blob !== "undefined" && raw instanceof Blob) return "Blob";
    const t = typeof raw;
    return t === "object" || t === "function" ? t : "desconocido";
  } catch {
    return "desconocido";
  }
}

export function viewerInvalidDetailMessage(detail: InvalidViewerDetail): string {
  const genLabel = detail.gen === null ? "sin gen" : `gen ${detail.gen}`;
  return (
    `evento de visor inválido (detail sin ${detail.field} Blob, ` +
    `llegó ${detail.received}; ${genLabel}). El zip-8 está exonerado.`
  );
}

/** Token de generacion del evento vultus:meshes: entero >= 0 o null. Total. */
export function parseGenToken(raw: unknown): number | null {
  if (typeof raw !== "number" || !Number.isInteger(raw) || raw < 0) return null;
  return raw;
}

/** Stale si la entrante es estrictamente menor que la vigente; sin gen no hay stale. */
export function isStaleGen(incoming: number | null, current: number | null): boolean {
  if (incoming === null || current === null) return false;
  return incoming < current;
}

/** Mapeo exhaustivo error -> estado; StaleLoad es null (ignorar en silencio). */
export function viewerErrorStatus(error: ViewerLoadError): ViewerFaceStatus | null {
  switch (error.kind) {
    case "ParseError":
      return "invalid";
    case "WebGLError":
      return "unavailable";
    case "CancelledError":
      return "cancelled";
    case "StaleLoad":
      return null;
    default:
      return assertNever(error);
  }
}

/** Chequeo total del duo de sondas: nombres, metal y forma sanos. */
export function checkLightProbes(
  probes: readonly LightProbe[],
): Result<readonly LightProbe[], StudioConfigError> {
  if (probes.length !== 2) {
    return { ok: false, error: { kind: "InvalidProbeCount", received: probes.length } };
  }
  if (probes[0]?.name !== "chrome" || probes[1]?.name !== "graphite") {
    return { ok: false, error: { kind: "InvalidProbeCount", received: probes.length } };
  }
  for (const probe of probes) {
    if (!Number.isFinite(probe.metalness) || probe.metalness <= 0 || probe.metalness > 1) {
      return { ok: false, error: { kind: "InvalidProbeMetal", probe: probe.name } };
    }
    if (
      !Number.isFinite(probe.roughness) ||
      probe.roughness <= 0 ||
      probe.roughness >= 1 ||
      !Number.isFinite(probe.radius) ||
      probe.radius <= 0 ||
      probe.position.length !== 3
    ) {
      return { ok: false, error: { kind: "InvalidProbeShape", probe: probe.name } };
    }
    for (const axis of probe.position) {
      if (!Number.isFinite(axis)) {
        return { ok: false, error: { kind: "InvalidProbeShape", probe: probe.name } };
      }
    }
  }
  return { ok: true, value: probes };
}

export function studioConfigMessage(error: StudioConfigError): string {
  switch (error.kind) {
    case "InvalidBackground":
      return "fondo de estudio invalido: solo blanco 0xffffff";
    case "InvalidLightCount":
      return `estudio incompleto: se esperaban 3 luces, llegaron ${error.received}`;
    case "InvalidIntensity":
      return `luz ${error.light} con intensidad fuera de rango`;
    case "InvalidPosition":
      return `luz ${error.light} con posicion invalida (eje no finito)`;
    case "InvalidProbeCount":
      return `sondas incompletas: se esperaban cromo + grafito, llegaron ${error.received}`;
    case "InvalidProbeMetal":
      return `sonda ${error.probe} sin metal (metalness fuera de (0,1])`;
    case "InvalidProbeShape":
      return `sonda ${error.probe} con forma invalida (rugosidad/radio/posicion)`;
    default:
      return assertNever(error);
  }
}
