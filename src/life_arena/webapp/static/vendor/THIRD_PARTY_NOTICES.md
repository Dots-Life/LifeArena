# 3D viewer dependencies

The human review panel uses the files below to display 3D submissions. All eight files are unmodified copies from [Three.js r170](https://github.com/mrdoob/three.js/tree/r170).

## Three.js r170

Copyright © 2010-2024 three.js authors. See the [MIT license](three.LICENSE.txt).

| File | Upstream location |
|---|---|
| [three.module.js](three.module.js) | [build](https://github.com/mrdoob/three.js/blob/r170/build/three.module.js) |
| [OrbitControls.js](controls/OrbitControls.js) | [controls](https://github.com/mrdoob/three.js/blob/r170/examples/jsm/controls/OrbitControls.js) |
| [GLTFLoader.js](loaders/GLTFLoader.js) | [loaders](https://github.com/mrdoob/three.js/blob/r170/examples/jsm/loaders/GLTFLoader.js) |
| [DRACOLoader.js](loaders/DRACOLoader.js) | [loaders](https://github.com/mrdoob/three.js/blob/r170/examples/jsm/loaders/DRACOLoader.js) |
| [BufferGeometryUtils.js](utils/BufferGeometryUtils.js) | [utils](https://github.com/mrdoob/three.js/blob/r170/examples/jsm/utils/BufferGeometryUtils.js) |

## Draco 1.5.6

[Google Inc. and other contributors](draco/AUTHORS). See the [Draco license](draco/LICENSE.txt) for the Apache License 2.0 terms.

The [decoder distribution](https://github.com/mrdoob/three.js/tree/r170/examples/jsm/libs/draco/gltf) includes [draco_decoder.js](draco/draco_decoder.js), [draco_decoder.wasm](draco/draco_decoder.wasm), and [draco_wasm_wrapper.js](draco/draco_wasm_wrapper.js). Three.js [updated these glTF decoders to version 1.5.6](https://github.com/mrdoob/three.js/commit/a79f0788dced39e925d001a9566931f03d984951). The Three.js loader and the Draco decoders have separate licenses.
