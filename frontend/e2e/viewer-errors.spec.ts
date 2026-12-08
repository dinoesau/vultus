import { test, expect, type Page } from "@playwright/test";
import { readFileSync } from "fs";
import { fileURLToPath } from "url";

// Story-178 (S5): errores por fase + carrera vultus:clear + token de gen.
// Headless contra el front servido: dispara eventos DOM reales y aserta
// el status del visor. Given-When-Then como acceptance del issue #178.
const FRONT = process.env.FRONT_URL ?? "http://localhost:4321";
const FIXTURES = fileURLToPath(new URL("./fixtures/", import.meta.url));
const REAL = `${FIXTURES}real/`;

function readReal(name: string): Buffer {
  return readFileSync(`${REAL}${name}`);
}

// S5b (#193 VISOR): despacho de bytes reales por la costura del evento.
// Solo conducta externa: status, links blob: y canvas no vacios.
async function dispatchRealMeshes(page: Page, files: { meshA: Buffer; meshB: Buffer; pbrA: Buffer; pbrB: Buffer }, gen: number): Promise<void> {
  const payload = {
    meshA: files.meshA.toString("base64"),
    meshB: files.meshB.toString("base64"),
    pbrA: files.pbrA.toString("base64"),
    pbrB: files.pbrB.toString("base64"),
    gen,
  };
  await page.evaluate((p: { meshA: string; meshB: string; pbrA: string; pbrB: string; gen: number }) => {
    const toBlob = (b64: string, type: string): Blob => {
      const bin = atob(b64);
      const bytes = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i += 1) bytes[i] = bin.charCodeAt(i);
      return new Blob([bytes.buffer as ArrayBuffer], { type });
    };
    // Tipo vacio como JSZip async("blob"): el visor olfatea por contenido.
    window.dispatchEvent(
      new CustomEvent("vultus:meshes", {
        detail: {
          meshA: toBlob(p.meshA, ""),
          meshB: toBlob(p.meshB, ""),
          pbrA: toBlob(p.pbrA, ""),
          pbrB: toBlob(p.pbrB, ""),
          gen: p.gen,
        },
      }),
    );
  }, payload);
}

test("178 Given loadAsync en vuelo, When vultus:clear revoca URLs, Then cancelada y nunca invalid", async ({
  page,
}) => {
  await page.goto(FRONT);
  const status = page.locator("#viewer-3d-status");
  await expect(status).toContainText(/neutro/);
  // Blobs que fallan en parse + clear en el mismo task: el fetch del blob
  // revocado resuelve tras el clear y debe clasificarse como cancelada.
  await page.evaluate(() => {
    const blob = (s: string) => new Blob([s], { type: "model/gltf-binary" });
    window.dispatchEvent(
      new CustomEvent("vultus:meshes", {
        detail: { meshA: blob("no-es-un-glb-a"), meshB: blob("no-es-un-glb-b"), gen: 1 },
      }),
    );
    window.dispatchEvent(new Event("vultus:clear"));
  });
  await expect(status).toContainText(/cancelada/, { timeout: 15000 });
  await expect(status).not.toContainText(/GLB invalido/);
  await expect(status).not.toContainText(/revisa el zip/);
});

test("178 Given reintento con gen nueva, When llega meshes viejo, Then el visor lo ignora", async ({
  page,
}) => {
  await page.goto(FRONT);
  // Observable sincrono: el evento stale retorna antes de recrear URLs,
  // asi que el href expuesto por la gen vigente no cambia.
  const seen = await page.evaluate(() => {
    const linkA = document.getElementById("download-mesh-a");
    const blob = (s: string) => new Blob([s], { type: "model/gltf-binary" });
    window.dispatchEvent(
      new CustomEvent("vultus:meshes", {
        detail: { meshA: blob("nueva-a"), meshB: blob("nueva-b"), gen: 5 },
      }),
    );
    const hrefFresh = linkA instanceof HTMLAnchorElement ? linkA.href : null;
    window.dispatchEvent(
      new CustomEvent("vultus:meshes", {
        detail: { meshA: blob("vieja-a"), meshB: blob("vieja-b"), gen: 3 },
      }),
    );
    const hrefAfterStale = linkA instanceof HTMLAnchorElement ? linkA.href : null;
    return { hrefFresh, hrefAfterStale };
  });
  expect(seen.hrefFresh).not.toBeNull();
  expect(seen.hrefAfterStale).toBe(seen.hrefFresh);
});

test("178 Given blobs rotos sin clear, When falla loadAsync, Then invalid con fase + cara + causa", async ({
  page,
}) => {
  await page.goto(FRONT);
  const status = page.locator("#viewer-3d-status");
  await page.evaluate(() => {
    const blob = (s: string) => new Blob([s], { type: "model/gltf-binary" });
    window.dispatchEvent(
      new CustomEvent("vultus:meshes", {
        detail: { meshA: blob("roto-a"), meshB: blob("roto-b"), gen: 9 },
      }),
    );
  });
  // Sin clear en vuelo el parse roto si culpa al zip, con fase y cara.
  await expect(status).toContainText(/GLB invalido/, { timeout: 15000 });
  await expect(status).toContainText(/fase parse/);
  await expect(status).toContainText(/cara [AB]/);
});

test("193 Given meshes reales pesados del job bc741823, When vultus:meshes, Then ready con links blob: y canvas no vacios", async ({
  page,
}) => {
  test.setTimeout(120_000);
  await page.route(/^https?:\/\/(?!localhost|127\.0\.0\.1).*/, (route) => route.abort());
  await page.goto(FRONT);
  const status = page.locator("#viewer-3d-status");
  await expect(status).toContainText(/neutro/);

  // When: GLB reales 745KB/736KB + PBR reales 512 por la costura del evento.
  await dispatchRealMeshes(
    page,
    { meshA: readReal("mesh_a.glb"), meshB: readReal("mesh_b.glb"), pbrA: readReal("pbr_a.png"), pbrB: readReal("pbr_b.png") },
    21,
  );

  // Then: parse sano llega a ready (el fix fue mensaje, no bytes).
  await expect(status).toContainText(/cara real lista/, { timeout: 60_000 });
  for (const id of ["download-mesh-a", "download-mesh-b"] as const) {
    const link = page.locator(`#${id}`);
    await expect(link).toBeVisible();
    await expect(link).toHaveAttribute("href", /^blob:/);
  }
  const shotA = await page.getByTestId("viewer-3d-a").screenshot();
  const shotB = await page.getByTestId("viewer-3d-b").screenshot();
  expect(shotA.length).toBeGreaterThan(1500);
  expect(shotB.length).toBeGreaterThan(1500);
  expect(shotA.equals(shotB)).toBe(false);
});

test("193 Given mesh real corrupto, When vultus:meshes, Then parse/invalid con fase sin ready", async ({
  page,
}) => {
  test.setTimeout(120_000);
  await page.route(/^https?:\/\/(?!localhost|127\.0\.0\.1).*/, (route) => route.abort());
  await page.goto(FRONT);
  const status = page.locator("#viewer-3d-status");
  await expect(status).toContainText(/neutro/);

  const good = readReal("mesh_a.glb");
  const badMagic = Buffer.from(good);
  badMagic.write("XXXX", 0);
  const badTotal = Buffer.from(good);
  badTotal.writeUInt32LE(good.length + 999, 8);
  const pbr = readReal("pbr_a.png");

  for (const [label, broken] of [["magia-rota", badMagic], ["total-descuadrado", badTotal]] as const) {
    await dispatchRealMeshes(page, { meshA: broken, meshB: broken, pbrA: pbr, pbrB: pbr }, 22);
    await expect(status).toContainText(/parse|GLB invalido/i, { timeout: 30_000 });
    await expect(status).toContainText(/fase parse/);
    await expect(status).not.toContainText(/cara real lista/);
    void label;
  }
});

test("193 Given detail sin Blobs, When vultus:meshes, Then diagnostico de evento sin culpar al zip", async ({
  page,
}) => {
  await page.goto(FRONT);
  const status = page.locator("#viewer-3d-status");
  await expect(status).toContainText(/neutro/);
  await page.evaluate(() => {
    window.dispatchEvent(
      new CustomEvent("vultus:meshes", { detail: { meshA: "no-es-un-blob", gen: 23 } }),
    );
  });
  // Wiring roto, no bytes: nombra el campo sin decir GLB invalido ni revisa-el-zip.
  await expect(status).toContainText(/evento de visor inválido/, { timeout: 15000 });
  await expect(status).toContainText(/meshA/);
  await expect(status).not.toContainText(/GLB invalido/);
  await expect(status).not.toContainText(/revisa el zip/);
});
