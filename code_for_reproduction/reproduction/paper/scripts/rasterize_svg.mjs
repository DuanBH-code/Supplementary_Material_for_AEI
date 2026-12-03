import { createRequire } from 'node:module';
const require = createRequire(import.meta.url);
const [sharpPath, source, destination, widthText, heightText, dpiText] = process.argv.slice(2);
const sharp = require(sharpPath);
const width = Number(widthText), height = Number(heightText), dpi = Number(dpiText);
// SVG canvas is 1000 units wide. Rasterise at the intended scale and retain
// 1000 dpi metadata for its 16 cm print width; this is not bitmap upsampling.
await sharp(source, { density: 72 * width / 1000 })
  .resize(width, height, { fit: 'fill' })
  .flatten({ background: '#ffffff' })
  .withMetadata({ density: dpi })
  .png()
  .toFile(destination);
