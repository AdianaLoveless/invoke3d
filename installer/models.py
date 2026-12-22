"""Pinned weights for the standalone installer. No model data or account tokens.

Each file row names the remote path, byte count, SHA-256 and, when needed,
a different filename under the destination directory. The two UltraTex files
use the authors' ModelScope revisions. All other sources are Hugging Face.
WTiVo has code dependencies only. TRELLIS.2 and Pixal3D share an encoder and VAE.
"""

_DIRECT = "custom_nodes/ComfyUI-Direct3D-V3-1.1-comfyui_nodes/models/Direct3D-V3-1.1"
_HUB = "https://huggingface.co/"
_ULTRA = "https://www.modelscope.ai/models/Yibo-Zhang/UltraTex"
_META = "facebook/dinov3-vith16plus-pretrain-lvd1689m"


def _files(repo, revision, directory, files):
    source = _ULTRA if repo == _ULTRA else _HUB + repo
    for remote, size, sha256, *rename in files:
        item = {
            "path": directory + "/" + (rename[0] if rename else remote),
            "url": f"{source}/resolve/{revision}/{remote}",
            "source": source, "size": size, "sha256": sha256,
        }
        if repo == _META:
            item.update(
                url=None,
                source=f"{source}/tree/{revision}",
                note=f"Request access from Meta on Hugging Face, then download {remote} from the linked revision.",
            )
        yield item


def entries(features):
    """Yield distinct files for the selected worker features in installation order."""
    if "direct" in features:
        yield from _files(
            _META, "c807c9eeea853df70aec4069e6f56b28ddc82acc",
            _DIRECT + "/image_encoder", (
                ("config.json", 744,
                 "35770e98e425c9383534bcbfa7f3b7a3cb1d943f6d26a37d7d19fea0735eab57"),
                ("preprocessor_config.json", 585,
                 "960c41d1f3a7778b936365769a2d90550b318a6c0a53a0296957adacfe5e0dd7"),
                ("model.safetensors", 3_362_432_800,
                 "3e1d4d18b9bfa9f28fad8e9de6a783f1313532d3460efa4cd0b12521d81d1a4d"),
            ),
        )
        yield from _files(
            "visualbruno/Direct3D-V3-1.1-int8", "321f36f9e0838047361e90700fea70bb5612e9c2",
            _DIRECT, (
                ("shape_transformers_512/config.json", 560,
                 "9f74e2d624c1e00c5ca7f34fdc2679aaabaedf8d13a7769f9ff728d8e34f00f0"),
                ("shape_transformers_512/model.safetensors", 1_713_254_124,
                 "0f707e945634f3ea8515e239924703f24ed7d41198c865e9c7db2d07956f902a"),
                ("shape_transformers_1024/config.json", 562,
                 "613d7eb22086b8e9bfbb62b514deb823c4e586595265c87d5fd498583cb05f66"),
                ("shape_transformers_1024/model.safetensors", 1_713_254_124,
                 "19165c95d28c61fd9c8e994e7b272c65ed797773ff8498cc001a0cd373219bb7"),
                ("shape_transformers_1536/config.json", 562,
                 "e9fe76c69086725ee84fe72ca16b09a351df48d810709ab43540dc8be32f2d80"),
                ("shape_transformers_1536/model.safetensors", 1_713_254_124,
                 "1e9fd111f1900be227e80182f0de1972ff30129324e27b5cd9cad7fb911786f9"),
            ),
        )

    if "vecshape" in features:
        yield from _files(
            "MostAadTech/VecShape_int8", "a0fe031d8b21b3f6e87f3127dfb1cee37de39182",
            "models/VecShape_int8", (
                ("LICENSE", 1_078,
                 "348c7bf68137381be36ac3876daf2db55a8cd51a393fef0c8e5558962481f3d2"),
                ("config.json", 40,
                 "b1a5b5d1e10a321c414ce6fc080323e65f4b5cb57e8856cf7cd1c930f6e16809"),
                ("model_index.json", 294,
                 "a3d71341282319ac7159f1a17f9d9c26938ddf24747ca2c0135cc9182f74eae8"),
                ("quantization.json", 177,
                 "b3a7795ad9b94a7f6eff4b6a208b3928f5363d0635ae7527560e9e513b61e3aa"),
                ("dit/config.json", 113,
                 "8438768b6fb2989292e73d51f147c9f896e890541a0b50d823839d47f51405f8"),
                ("dit/model.safetensors", 3_772_747_600,
                 "85b998bafffb728308ab6fc5a2e9ed7126356f893366844eea97b9df1540dcda"),
                ("vea/config.json", 498,
                 "34f6d1da1ae072371d4240d2b4af54cdba4b196adeb55ccd19e57c19cf8a1fd2"),
                ("vea/model.safetensors", 1_191_178_916,
                 "dc47f1fef2af60aa058cdddca4273f63b73132af0c88a81b5ec722c47196bfd0"),
            ),
        )
        yield from _files(
            "facebook/dinov2-large", "47b73eefe95e8d44ec3623f8890bd894b6ea2d6c",
            "models/facebook/dinov2-large", (
                ("config.json", 549,
                 "12df51c069a2dc1305e34ba71ef58bc2407ea553b75f4722a1715c1bce3bbed0"),
                ("preprocessor_config.json", 436,
                 "14e780d86fa1861f8751f868d7f45425b5feb55c38ca26f152ca5097ab30f828"),
                ("model.safetensors", 1_217_522_888,
                 "399fba97a95f22c36834418bc69373364a99af3a1153da1c0fb31db567c92e23"),
            ),
        )

    if "cutout" in features:
        yield from _files(
            "Comfy-Org/BiRefNet", "884af709e9b795d89dafbf97f29c8d6a2386f5c6",
            "models", (
                ("background_removal/birefnet.safetensors", 444_473_596,
                 "9ab37426bf4de0567af6b5d21b16151357149139362e6e8992021b8ce356a154"),
            ),
        )

    if "trellis2" in features or "pixal3d" in features:
        yield from _files(
            "Comfy-Org/Pixal3D", "18e1dedea2294d98e81a74897e6e760fb268ac07",
            "models", (
                ("clip_vision/dino_v3_L_naf_fp32.safetensors", 1_215_214_176,
                 "4ad2ec4e0879a5b5b04cd97325cc37da954a7b6edca5170b86510f17f2b2290f"),
                ("vae/trellis_2_shape_vae_bf16.safetensors", 1_095_844_024,
                 "de0cb4949a76c59ee5c091a995a69bcc8c51d5aeda939f0c641a50d2a72341f4"),
            ),
        )

    if "trellis2" in features:
        yield from _files(
            "Comfy-Org/TRELLIS.2", "430a9d09b2416687018c8fe8edced2ad4858a439",
            "models", (
                ("diffusion_models/trellis_2_int8_convrot.safetensors", 5_253_048_192,
                 "d01952ad137213f6a868f86b6b877026276f84af5eec23069217475a0bad3a31"),
            ),
        )

    if "pixal3d" in features:
        yield from _files(
            "Comfy-Org/Pixal3D", "18e1dedea2294d98e81a74897e6e760fb268ac07",
            "models", (
                ("diffusion_models/pixal3d_multiview_int8_convrot.safetensors", 5_584_555_824,
                 "6b1eb3328930d921d3b57508d9c46cceec1c174dcedeebc14f176ab67d49f477"),
            ),
        )

    if "bf16" in features:
        yield from _files(
            "Comfy-Org/Direct3D-v3", "87eb28efa85057d6b2b4843b2641b22df8ede363",
            "models", (
                ("diffusion_models/direct3d_v3_1.1_512_bf16.safetensors", 3_041_896_250,
                 "3a68b77e940f4a682e91f7ae588cfd82e51d9fcd9311c81bac0a5dffe4f185d4"),
                ("diffusion_models/direct3d_v3_1.1_1024_bf16.safetensors", 3_041_896_250,
                 "be7c985be1f7634f482ed81cc832bc8cba8efd734e5c450b5804cbfe835c142f"),
                ("diffusion_models/direct3d_v3_1.1_1536_bf16.safetensors", 3_041_896_250,
                 "5219c9d9f03b9212246c7683da1ea77cb679d340fc9f152329c42b698baae094"),
            ),
        )

    if "ultratex" in features:
        yield from _files(
            "unsloth/Qwen3-8B-GGUF", "a6adef130ffb23ddaf1a62fec9dced968c9bc482",
            "models/text_encoders", (
                ("Qwen3-8B-Q6_K.gguf", 6_725_900_096,
                 "0eaec718fdeab0f429dfa0ec481c090388811f5e63785ddb582292f4ef3c3827"),
            ),
        )
        yield from _files(
            "unsloth/FLUX.2-klein-base-9B-GGUF", "62ede6c5d20015b63112603ae59b556ca75f5bc9",
            "models/diffusion_models", (
                ("flux-2-klein-base-9b-Q4_0.gguf", 5_616_228_640,
                 "02d4c2b55b5a6d4aca65eafd0f0eabe8c1e3837391042b6879be04eb99c7e116"),
            ),
        )
        yield from _files(
            "Comfy-Org/Flux-2-Klein-9B", "1138ce884c8e977cdacacbe779784fec4426bb3f",
            "models/vae", (
                ("split_files/vae/flux2-vae.safetensors", 336_211_292,
                 "868fe7b343cc8f3a19dbcfcafbc3d5f888802be3f89bd81b65b3621a066ce8f3", "flux2-vae.safetensors"),
            ),
        )
        yield from _files(
            _ULTRA, "526614b481738d367f91889e531b6e30545fdf59",
            "models/loras", (
                ("flux2/lora/dit_lora.safetensors", 478_172_752,
                 "3b1915177a81bc2ab43f501355bf39113df0128e6cbc6fedf8b8621d5e06a01c", "ultratex_flux2.safetensors"),
            ),
        )
        yield from _files(
            _ULTRA, "13bfe2d6bab5325141203902a3cd671b7faacfcb",
            "models/ultratex", (
                ("flux2/decoder.pt", 99_261_764,
                 "981dc4c52481687c6da4e6211617615a2b2bcc33456e1953ee6c5478aa00025b", "ultratex_flux2_decoder.pt"),
            ),
        )
