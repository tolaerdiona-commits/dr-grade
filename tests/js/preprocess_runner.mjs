// Test helper: node preprocess_runner.mjs <preprocess.js> <in.rgb> <w> <h> <size> <out.rgb>
// Runs the browser preprocessing on raw RGB bytes so pytest can compare with Python.
import { readFileSync, writeFileSync } from "node:fs";
import { pathToFileURL } from "node:url";

const [modPath, inPath, w, h, size, outPath] = process.argv.slice(2);
const { preprocess } = await import(pathToFileURL(modPath).href);
const img = { data: new Uint8Array(readFileSync(inPath)), width: +w, height: +h };
const out = preprocess(img, +size);
writeFileSync(outPath, out.data);
