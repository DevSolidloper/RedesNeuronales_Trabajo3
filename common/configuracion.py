"""Carga de configuración YAML con sobreescrituras desde la línea de comandos (`--set clave.sub=valor`)."""
import copy

import yaml


def cargar_yaml(ruta):
    with open(ruta, encoding="utf-8") as f:
        return yaml.safe_load(f)


def aplicar_sets(cfg, sets):
    """Aplica una lista de textos 'a.b.c=valor' sobre una copia de cfg. El valor se interpreta como YAML
    (números, booleanos, listas, null). La clave debe existir (evita errores de digitación)."""
    cfg = copy.deepcopy(cfg)
    for s in sets or []:
        if "=" not in s:
            raise ValueError(f"--set espera clave=valor, se recibió '{s}'")
        clave, valor = s.split("=", 1)
        partes = clave.strip().split(".")
        nodo = cfg
        for p in partes[:-1]:
            if p not in nodo:
                raise KeyError(f"Clave inexistente en la config: '{clave}' (falla en '{p}')")
            nodo = nodo[p]
        if partes[-1] not in nodo:
            raise KeyError(f"Clave inexistente en la config: '{clave}'")
        nodo[partes[-1]] = yaml.safe_load(valor)
    return cfg


def agregar_argumentos(parser, config_defecto):
    """Agrega --config y --set (repetible) a un argparse.ArgumentParser."""
    parser.add_argument("--config", default=config_defecto, help="ruta del YAML de configuración (defecto: %(default)s)")
    parser.add_argument("--set", dest="sets", action="append", default=[], metavar="CLAVE=VALOR",
                        help="sobreescribe una clave de la config, p. ej. --set mlp.unidades=64 (repetible)")


def cargar_con_sets(ruta, sets):
    return aplicar_sets(cargar_yaml(ruta), sets)


def aplicar_dict(cfg, cambios):
    """Como aplicar_sets pero con un dict {'a.b.c': valor}. Los valores numpy se convierten a tipos nativos de Python."""
    sets = []
    for k, v in cambios.items():
        if hasattr(v, "item"):
            v = v.item()
        sets.append(f"{k}={yaml.safe_dump(v, default_flow_style=True).strip().removesuffix('...').strip()}")
    return aplicar_sets(cfg, sets)


def guardar_yaml(cfg, ruta, encabezado=""):
    """Escribe una config completa en YAML (con un comentario inicial opcional)."""
    with open(ruta, "w", encoding="utf-8") as f:
        if encabezado:
            f.write("".join(f"# {linea}\n" for linea in encabezado.splitlines()))
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False, default_flow_style=False)
