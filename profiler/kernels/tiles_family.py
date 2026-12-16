"""Paired launches on identical inputs. Tile zero is the selected module's production geometry."""

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from profiler.adapter import Adapter
from profiler.kernels.dense_family import _dense
from profiler.kernels.expert_family import _BYTES, _expert
from profiler.kernels.native import Native, _apply, _rewrite, native
from profiler.kernels.qwen4_family import _FLASH_INDEX, _FLASH_VISION, _INDEX, _VISION
from profiler.spec import Schedule

_Tile = tuple[int, int, int]


def _tiles(spec: Native, tiles: list[_Tile], change: Callable[[Path, _Tile], Native]) -> Adapter:
    def launch(params: Schedule) -> list[str]:
        return list(map(str, tiles[params["tile"]]))

    def apply(root: Path, params: Schedule) -> None:
        selected = change(root, tiles[params["tile"]]) if params["tile"] else spec
        _apply(selected, root, params)

    table = ",".join("{" + ",".join(map(str, t)) + "}" for t in tiles)
    base = native(replace(spec, name=spec.name + "-tiles", defines=spec.defines + f"#define PROFILE_TILES {table}\n"))
    kernel = replace(
        base.kernel,
        axes={"tile": tuple(range(len(tiles))), **base.kernel.axes},
        baseline={"tile": 0, **base.kernel.baseline},
        apply=apply,
    )
    return replace(
        base,
        kernel=kernel,
        sources=(*base.sources, Path(__file__)),
        check_arguments=launch,
        arguments=lambda p, rounds: [str(rounds), *launch(p)],
        comparison_supported=lambda p: p["tile"] == 0,
    )


def _products(bf: bool) -> Adapter:
    spec = _dense(bf)

    def change(root: Path, tile: _Tile) -> Native:
        n, m, local = tile
        tm, tn, sg = m // 8, n // local, local // 16
        flags = "OPTIONS " + ("-DBF16 " if bf else "")
        before = f"engine_add_kernel_module({spec.module} SOURCE kernels/gemm.cl SOURCE_HPG kernels/gemm_hpg.cl\n"
        before += " " * 25 + flags
        _rewrite(
            root / "kernels/CMakeLists.txt",
            before + "-cl-intel-256-GRF-per-thread)",
            before + f"-DTM={tm} -DTN={tn} -DGEMM_SG={sg})",
        )
        return _dense(bf, tm, tn, sg)

    return _tiles(spec, [(128, 64, 64), (64, 32, 64), (128, 32, 64), (288, 32, 144), (352, 32, 176)], change)


def _index(spec: Native) -> Adapter:
    def change(root: Path, tile: _Tile) -> Native:
        n, m, local = tile
        _rewrite(root / spec.cl, "#define IDX_XMX_ROWS 16", f"#define IDX_XMX_ROWS {m}")
        _rewrite(root / spec.cl, "#define IDX_XMX_TB 2", f"#define IDX_XMX_TB {n // local}")
        return spec

    tiles = [(local * tb, m, local) for m in (16, 8) for tb in (2, 1) for local in (64, 32, 128)]
    return _tiles(spec, tiles, change)


def _vision(spec: Native) -> Adapter:
    def change(root: Path, tile: _Tile) -> Native:
        factor = "16u" if spec is _FLASH_VISION else "16"
        _rewrite(
            root / spec.cl,
            f"t0 = {factor} * get_group_id(1)",
            f"t0 = {factor} * (get_group_id(1) * get_num_sub_groups() + get_sub_group_id())",
        )
        return spec

    return _tiles(spec, [(1, n, n) for n in (16, 32, 64, 128)], change)


ADAPTERS = [
    _products(True),
    _products(False),
    _index(_INDEX),
    _index(_FLASH_INDEX),
    _vision(_VISION),
    _vision(_FLASH_VISION),
]


def _experts(kind: str, gate: bool, file: bool) -> Adapter:
    spec = _expert(kind, gate, file)
    width = 320 if gate else 2560
    spec = replace(spec, shapes=[{**shape, "rows": width} for shape in spec.shapes])

    def change(root: Path, tile: _Tile) -> Native:
        local = tile[2]
        condition = spec.prefix.replace("QG_WIDTH == 64 && ", "")
        old = "#ifndef QG_WIDTH\n#define QG_WIDTH 64\n#endif"
        new = f"#ifndef QG_WIDTH\n{condition}#define QG_WIDTH {local}\n#else\n#define QG_WIDTH 64\n#endif\n#endif"
        _rewrite(root / spec.cl, old, new)
        return replace(spec, prefix=spec.prefix.replace("QG_WIDTH == 64", f"QG_WIDTH == {local}"))

    return _tiles(spec, [(n, 1, n) for n in (64, 32, 128, 160) if width % n == 0 and (gate or n != 160)], change)


ADAPTERS.extend(_experts(kind, gate, file) for kind in _BYTES for gate in (True, False) for file in (False, True))
