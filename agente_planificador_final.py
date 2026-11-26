# -*- coding: utf-8 -*-
"""
AGENTE PLANIFICADOR para obtener la licencia de conducir por primera vez (SEGIP, Bolivia)
Examen Final - Inteligencia Artificial 2.2026

Tipo de agente: BASADO EN OBJETIVOS (planificador).
  * Estado    : conjunto de requisitos que el usuario YA cumple.
  * Acciones  : pasos del trámite, cada uno con precondiciones, efectos, costo y tiempo.
  * Objetivo  : tener la licencia.
  * Búsqueda  : costo uniforme (Dijkstra) sobre el espacio de estados -> plan de menor costo.
    Hay rutas alternativas (curso normal o intensivo), así que la búsqueda decide de verdad.
  * Prioridad : "tengo prisa" sube el valor de un día de espera y cambia el plan elegido.
  * Calendario: además de la suma en secuencia, calcula los días reales si se hace en paralelo
    lo que se pueda (camino crítico).
  * Replanifica cuando el usuario informa un cambio ("reprobé el práctico", "perdí la cédula").
  * Algoritmo genético: elige la mejor autoescuela y centro médico; su resultado
    alimenta el costo de las acciones antes de planificar.

Uso:
    python agente_planificador.py              # conversación con el agente
    python agente_planificador.py escenarios   # cinco escenarios de ejemplo (replanificación, prisa, negaciones)
    python agente_planificador.py pruebas      # pruebas automáticas

Los costos y tiempos son DATOS DE EJEMPLO; la lista de requisitos está en construir_acciones()
y debe contrastarse con lo que indique el SEGIP.
"""
import heapq
import itertools
import random
import re
import sys
import unicodedata
import unittest
from dataclasses import dataclass

PESO_DIA = 8      # cuántos Bs "vale" un día de espera (se usa en la búsqueda y en el AG)
PESO_PRISA = 40   # valor de un día cuando el usuario dice que tiene prisa


# ======================================================================
# 1. MODELO DEL PROBLEMA: acciones, estado y objetivo
# ======================================================================
@dataclass(frozen=True)
class Accion:
    nombre: str
    descripcion: str
    pre: frozenset        # hechos necesarios para poder ejecutarla
    efectos: frozenset    # hechos que logra
    costo: int            # Bs
    dias: int

    def costo_total(self, peso=PESO_DIA):
        return self.costo + peso * self.dias


# --- proveedores (datos de ejemplo) y algoritmo genético ----------------
AUTOESCUELAS = [("Autoescuela Illimani", 650, 25), ("Autoescuela Sol", 500, 40),
                ("Autoescuela Express", 800, 15), ("Autoescuela Económica", 420, 60)]
CENTROS = [("Clínica Vial A", 150, 1), ("Clínica Vial B", 120, 3),
           ("Centro Médico C", 200, 1), ("Centro Médico D", 100, 5)]


CURSO_INTENSIVO = (900, 10)   # (Bs, días) - dato de ejemplo; no entra al presupuesto del AG


def decodificar(cromosoma):
    """Cromosoma de 4 bits: [2 bits autoescuela][2 bits centro médico]."""
    return AUTOESCUELAS[int(cromosoma[:2], 2)], CENTROS[int(cromosoma[2:], 2)]


def aptitud(cromosoma, presupuesto=800, peso=PESO_DIA):
    a, c = decodificar(cromosoma)
    costo, dias = a[1] + c[1], a[2] + c[2]
    valor = -(costo + peso * dias)
    return valor - 10000 if costo > presupuesto else valor


def algoritmo_genetico(presupuesto=800, tam=12, generaciones=20, p_mut=0.1, semilla=42, peso=PESO_DIA):
    rng = random.Random(semilla)
    pob = ["".join(rng.choice("01") for _ in range(4)) for _ in range(tam)]
    historial = []
    for g in range(generaciones):
        pob.sort(key=lambda c: aptitud(c, presupuesto, peso), reverse=True)
        historial.append((g, pob[0], aptitud(pob[0], presupuesto, peso)))
        padres = pob[: tam // 2]                                   # selección
        hijos = []
        while len(padres) + len(hijos) < tam:
            a, b = rng.sample(padres, 2)
            k = rng.randint(1, 3)                                  # cruce de un punto
            hijo = a[:k] + b[k:]
            hijo = "".join(("1" if x == "0" else "0") if rng.random() < p_mut else x for x in hijo)
            hijos.append(hijo)
        pob = padres + hijos                                       # sustitución
    pob.sort(key=lambda c: aptitud(c, presupuesto, peso), reverse=True)
    return pob[0], historial


def construir_acciones(cromosoma):
    """Base de acciones del trámite. Los costos de curso y médico vienen del AG."""
    (aut, cen) = decodificar(cromosoma)
    F = frozenset
    return [
        Accion("tramitar_cedula", "Tramitar o renovar la cédula de identidad en el SEGIP",
               F(), F({"cedula"}), 50, 3),
        Accion("cursar_autoescuela", f"Hacer el curso en {aut[0]}",
               F({"mayor_18", "cedula"}), F({"curso"}), aut[1], aut[2]),
        # Ruta alternativa para el mismo hecho "curso": más caro pero mucho más corto.
        Accion("curso_intensivo", "Hacer el curso intensivo (modalidad acelerada)",
               F({"mayor_18", "cedula"}), F({"curso"}), CURSO_INTENSIVO[0], CURSO_INTENSIVO[1]),
        Accion("examen_teorico", "Rendir y aprobar el examen teórico",
               F({"curso"}), F({"teorico"}), 60, 1),
        Accion("examen_practico", "Rendir y aprobar el examen práctico de manejo",
               F({"curso", "teorico"}), F({"practico"}), 100, 1),
        Accion("examen_medico", f"Examen médico y psicotécnico en {cen[0]}",
               F({"mayor_18", "cedula"}), F({"medico"}), cen[1], cen[2]),
        Accion("pagar_valorado", "Pagar el valorado del trámite en el banco",
               F({"cedula"}), F({"pago"}), 200, 1),
        Accion("registro_segip", "Ir al SEGIP: huella, fotografía y entrega de la licencia",
               F({"cedula", "teorico", "practico", "medico", "pago"}), F({"licencia"}), 0, 1),
    ]


OBJETIVO = frozenset({"licencia"})


# ======================================================================
# 2. PLANIFICACIÓN: búsqueda de costo uniforme
# ======================================================================
def planificar(estado, acciones, objetivo=OBJETIVO, peso=PESO_DIA):
    """Devuelve la lista de acciones de menor costo total, o None si no hay plan."""
    inicio = frozenset(estado)
    contador = itertools.count()
    frontera = [(0, next(contador), inicio, [])]
    mejor = {}
    while frontera:
        costo, _, actual, plan = heapq.heappop(frontera)
        if objetivo <= actual:
            return ordenar(plan, inicio)
        if actual in mejor and mejor[actual] <= costo:
            continue
        mejor[actual] = costo
        for a in acciones:
            if a.pre <= actual and not a.efectos <= actual:
                heapq.heappush(frontera, (costo + a.costo_total(peso), next(contador),
                                          actual | a.efectos, plan + [a]))
    return None


def ordenar(plan, estado):
    """Reordena el plan de forma natural respetando precondiciones."""
    pendientes, actual, resultado = list(plan), set(estado), []
    while pendientes:
        for a in pendientes:
            if a.pre <= actual:
                resultado.append(a)
                actual |= a.efectos
                pendientes.remove(a)
                break
        else:                       # ninguna acción es ejecutable: evita un bucle infinito
            resultado.extend(pendientes)
            break
    return resultado


def dias_txt(n):
    return f"{n} día" + ("" if n == 1 else "s")


def calendario(plan, estado):
    """Días reales si se hace en paralelo lo que se pueda (camino crítico).
    Cada acción empieza cuando termina la última que produce sus precondiciones."""
    listo = {h: 0 for h in estado}          # hecho -> día en que está disponible
    horario = []
    for a in plan:
        inicio = max((listo[p] for p in a.pre), default=0)
        fin = inicio + a.dias
        horario.append((a, inicio, fin))
        for e in a.efectos:
            listo[e] = fin
    return horario, max((f for _, _, f in horario), default=0)


def causas_de_fallo(estado, acciones, objetivo=OBJETIVO):
    """Hechos que el usuario no tiene y que ninguna acción puede producir."""
    producibles = set().union(*(a.efectos for a in acciones))
    necesarios = set(objetivo).union(*(a.pre for a in acciones))
    return sorted(h for h in necesarios if h not in estado and h not in producibles)


# ======================================================================
# 3. PERCEPCIÓN: texto -> cambios de estado
# ======================================================================
def normalizar(t):
    t = unicodedata.normalize("NFD", t.lower())
    return "".join(c for c in t if unicodedata.category(c) != "Mn").strip()


PALABRAS_HECHO = {
    "cedula": ("cedula", "carnet", "carne"),
    "curso": ("curso", "autoescuela"),
    "teorico": ("teorico", "teoria"),
    "practico": ("practico", "manejo"),
    "medico": ("medico", "psicotecnico", "medica"),
    "pago": ("pago", "pague", "valorado", "deposito"),
}
PALABRAS_NEGATIVAS = {"no", "reprobe", "perdi", "fallo", "vencio", "falta", "aun", "todavia",
                      "nunca", "suspendieron", "robaron"}
# verbos que "reinician" la negación: "no tengo cédula y aprobé el curso" -> el curso SÍ se cumple
VERBOS = {"tengo", "tiene", "aprobe", "hice", "pague", "cumplo", "saque", "obtuve", "logre",
          "complete", "termine", "ya", "soy"}
PALABRAS_PRISA = {"prisa", "urgente", "rapido", "apurado", "apuro"}
PALABRAS_SIN_PRISA = {"economico", "barato", "ahorrar"}


def percibir_edad(t):
    """Edad a partir de 'N años', 'tengo N', 'mayor de edad' o 'menor de edad'.
    Ignora números largos (p. ej. el número de cédula)."""
    m = re.search(r"\b(\d{1,3})\s*anos\b", t) or re.search(r"\btengo\s+(\d{1,3})\b", t)
    if m and 5 <= int(m.group(1)) <= 120:
        return int(m.group(1))
    if re.search(r"\bmenor(es)? de (edad|18)\b", t):
        return 17          # representa "menor de edad"
    if re.search(r"\bmayor(es)? de (edad|18)\b", t):
        return 18          # representa "mayor de edad"
    return None


def percibir(texto):
    """Devuelve (agregar, quitar, edad) a partir de una frase del usuario."""
    t = normalizar(texto).replace(" ni ", " , no ")
    agregar, quitar = set(), set()
    edad = percibir_edad(t)
    previa_negativa = False
    for clausula in re.split(r",|;|\by\b|\.", t):
        palabras = set(re.findall(r"[a-z]+", clausula))
        negativa = bool(palabras & PALABRAS_NEGATIVAS)
        tiene_verbo = bool(palabras & VERBOS)
        # cláusula sin verbo ni negación ("... y curso") hereda la negación de la anterior
        efectiva_negativa = negativa or (not tiene_verbo and previa_negativa)
        for hecho, claves in PALABRAS_HECHO.items():
            if any(p.startswith(c) for p in palabras for c in claves):
                (quitar if efectiva_negativa else agregar).add(hecho)
        if negativa or tiene_verbo:
            previa_negativa = negativa
    return agregar, quitar, edad


def percibir_prioridad(texto):
    """'rapido' si tiene prisa, 'normal' si prefiere ahorrar, None si no dice nada."""
    palabras = set(re.findall(r"[a-z]+", normalizar(texto)))
    if palabras & PALABRAS_PRISA:
        # "sin prisa", "no tengo prisa" -> prioridad normal
        return "normal" if palabras & {"sin", "no", "nada"} else "rapido"
    if palabras & PALABRAS_SIN_PRISA:
        return "normal"
    return None


# ======================================================================
# 4. AGENTE
# ======================================================================
class Agente:
    def __init__(self, presupuesto=800):
        self.presupuesto = presupuesto
        self.peso = PESO_DIA                      # valor de un día de espera (Bs)
        self._reoptimizar()
        self.estado = set()
        self.plan = None

    def _reoptimizar(self):
        """El AG elige proveedores con el peso actual; luego se arma la base de acciones."""
        self.cromosoma, self.historial_ag = algoritmo_genetico(self.presupuesto, peso=self.peso)
        self.acciones = construir_acciones(self.cromosoma)

    def actualizar(self, texto):
        prioridad = percibir_prioridad(texto)
        if prioridad is not None:
            nuevo = PESO_PRISA if prioridad == "rapido" else PESO_DIA
            if nuevo != self.peso:
                self.peso = nuevo
                self._reoptimizar()
        agregar, quitar, edad = percibir(texto)
        if edad is not None:
            (self.estado.add if edad >= 18 else self.estado.discard)("mayor_18")
        self.estado |= agregar
        self.estado -= quitar
        return self.replanificar()

    def replanificar(self):
        self.plan = planificar(self.estado, self.acciones, peso=self.peso)
        return self.plan

    # ---- presentación -------------------------------------------------
    def describir_estado(self):
        nombres = {"mayor_18": "mayor de 18", "cedula": "cédula vigente", "curso": "curso aprobado",
                   "teorico": "teórico aprobado", "practico": "práctico aprobado",
                   "medico": "certificado médico", "pago": "valorado pagado"}
        tiene = [nombres[h] for h in nombres if h in self.estado]
        return "Cumples: " + (", ".join(tiene) if tiene else "nada todavía")

    def describir_plan(self):
        if self.plan is None:
            faltan = causas_de_fallo(self.estado, self.acciones)
            if "mayor_18" in faltan:
                return ("No existe un plan posible: el trámite exige ser mayor de 18 años y ninguna "
                        "acción del agente puede cambiar ese hecho.")
            return "No encuentro un plan posible con lo que me contaste."
        if not self.plan:
            return "Ya cumples todo."
        lineas = [self.describir_estado(), "Plan de menor costo:"]
        total_bs = total_dias = 0
        for i, a in enumerate(self.plan, 1):
            lineas.append(f"  {i}. {a.descripcion}  (Bs {a.costo}, {a.dias} d)")
            total_bs += a.costo
            total_dias += a.dias
        _, paralelo = calendario(self.plan, self.estado)
        lineas.append(f"Total estimado: Bs {total_bs}, {dias_txt(total_dias)} si se hacen uno tras otro; "
                      f"{dias_txt(paralelo)} si haces en paralelo lo que se pueda.")
        if self.peso != PESO_DIA:
            lineas.append("(Priorizando el tiempo: un día de espera pesa más que el dinero.)")
        return "\n".join(lineas)

    def explicar(self):
        if not self.plan:
            return "No hay plan que explicar."
        lineas = []
        horario, _ = calendario(self.plan, self.estado)
        for i, (a, ini, fin) in enumerate(horario, 1):
            pre = ", ".join(sorted(a.pre)) or "ninguna"
            lineas.append(f"  {i}. {a.nombre}: precondiciones [{pre}] -> logra {sorted(a.efectos)}"
                          f"  (día {ini} al {fin})")
        return "Por qué este orden (cada paso necesita lo que logran los anteriores):\n" + "\n".join(lineas)

    def proveedores(self):
        a, c = decodificar(self.cromosoma)
        return (f"Algoritmo genético: cromosoma {self.cromosoma} -> {a[0]} + {c[0]} "
                f"(Bs {a[1] + c[1]}, {a[2] + c[2]} días). Datos de ejemplo.")


# ======================================================================
# 5. INTERFAZ
# ======================================================================
AYUDA = ("Cuéntame tu situación con frases libres, por ejemplo: 'tengo 25 años y cédula', "
         "'aprobé el curso y el teórico', 'reprobé el práctico' o 'perdí la cédula'. "
         "Comandos: plan, por que, proveedores, estado, salir.")


def chat():
    ag = Agente()
    print("Agente planificador de licencia de conducir (SEGIP). " + AYUDA)
    print(ag.proveedores())
    while True:
        try:
            t = input("Tú: ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        c = normalizar(t)
        if c in ("salir", "chau", "adios"):
            print("Agente: ¡Suerte con tu licencia!")
            break
        if c in ("ayuda", "help"):
            print("Agente:", AYUDA)
        elif c in ("por que", "porque", "explicar"):
            print("Agente:", ag.explicar())
        elif c in ("proveedores", "optimizar"):
            print("Agente:", ag.proveedores())
        elif c == "estado":
            print("Agente:", ag.describir_estado())
        elif c == "plan":
            print("Agente:", ag.describir_plan())
        else:
            ag.actualizar(t)
            print("Agente:", ag.describir_plan())


ESCENARIOS = [
    ("Escenario 1: Ana, 25 años, solo tiene cédula", ["tengo 25 años y cédula"]),
    ("Escenario 2: replanificación. Ana avanza y luego reprueba el práctico",
     ["tengo 25 años, cédula, curso, teórico, práctico, médico y pago",
      "reprobé el práctico"]),
    ("Escenario 3: Luis, 17 años", ["tengo 17 años"]),
    ("Escenario 4: rutas alternativas. Ana tiene prisa (el curso intensivo gana)",
     ["tengo 25 años y cédula", "tengo mucha prisa", "ya no tengo prisa"]),
    ("Escenario 5: percepción con negación compartida",
     ["soy mayor de edad, no tengo cédula y curso"]),
]


def escenarios():
    for titulo, mensajes in ESCENARIOS:
        print("=" * 72, titulo, "=" * 72, sep="\n")
        ag = Agente()
        for m in mensajes:
            print("Tú:", m)
            ag.actualizar(m)
            print("Agente:", ag.describir_plan(), "\n")
    print("Por qué ese orden (escenario 1):")
    ag = Agente()
    ag.actualizar("tengo 25 años y cédula")
    print(ag.explicar())


# ======================================================================
# 6. PRUEBAS
# ======================================================================
class Pruebas(unittest.TestCase):
    def setUp(self):
        self.ag = Agente()

    def _ejecutable(self, estado, plan):
        actual = set(estado)
        for a in plan:
            self.assertTrue(a.pre <= actual, f"precondición incumplida en {a.nombre}")
            actual |= a.efectos
        self.assertTrue(OBJETIVO <= actual)

    # ---- planificador -------------------------------------------------
    def test_plan_valido_desde_cero(self):
        self.ag.actualizar("tengo 30 años")
        self.assertEqual(len(self.ag.plan), 7)
        self._ejecutable(self.ag.estado, self.ag.plan)

    def test_plan_es_optimo_frente_a_fuerza_bruta(self):
        """Prueba TODOS los subconjuntos de acciones y compara con el costo del plan encontrado."""
        for peso in (PESO_DIA, PESO_PRISA):
            estado = {"mayor_18", "cedula"}
            acciones = self.ag.acciones
            plan = planificar(estado, acciones, peso=peso)
            costo_plan = sum(a.costo_total(peso) for a in plan)
            mejor = None
            for r in range(len(acciones) + 1):
                for sub in itertools.combinations(acciones, r):
                    try:
                        self._ejecutable(estado, ordenar(list(sub), estado))
                    except (AssertionError, IndexError):
                        continue
                    c = sum(a.costo_total(peso) for a in sub)
                    mejor = c if mejor is None else min(mejor, c)
            self.assertEqual(costo_plan, mejor)

    def test_ya_cumple_todo_solo_registro(self):
        self.ag.actualizar("tengo 30 años, cédula, curso, teórico, práctico, médico y pago")
        self.assertEqual([a.nombre for a in self.ag.plan], ["registro_segip"])

    def test_menor_de_edad_sin_plan(self):
        self.ag.actualizar("tengo 17 años")
        self.assertIsNone(self.ag.plan)
        self.assertIn("mayor_18", causas_de_fallo(self.ag.estado, self.ag.acciones))
        self.assertIn("18", self.ag.describir_plan())

    def test_rutas_alternativas_sin_prisa_elige_autoescuela(self):
        self.ag.actualizar("tengo 25 años y cédula")
        nombres = [a.nombre for a in self.ag.plan]
        self.assertIn("cursar_autoescuela", nombres)
        self.assertNotIn("curso_intensivo", nombres)

    def test_rutas_alternativas_con_prisa_elige_intensivo(self):
        self.ag.actualizar("tengo 25 años y cédula, tengo mucha prisa")
        nombres = [a.nombre for a in self.ag.plan]
        self.assertIn("curso_intensivo", nombres)
        self.assertNotIn("cursar_autoescuela", nombres)
        self.ag.actualizar("ya no tengo prisa")          # vuelve a replanificar
        self.assertIn("cursar_autoescuela", [a.nombre for a in self.ag.plan])

    def test_calendario_en_paralelo(self):
        self.ag.actualizar("tengo 25 años y cédula")
        _, paralelo = calendario(self.ag.plan, self.ag.estado)
        secuencia = sum(a.dias for a in self.ag.plan)
        self.assertEqual((secuencia, paralelo), (49, 43))

    # ---- replanificación ---------------------------------------------
    def test_replanifica_si_reprueba_practico(self):
        self.ag.actualizar("tengo 25 años, cédula, curso, teórico, práctico, médico y pago")
        self.assertEqual(len(self.ag.plan), 1)
        self.ag.actualizar("reprobé el práctico")
        self.assertEqual([a.nombre for a in self.ag.plan], ["examen_practico", "registro_segip"])

    def test_replanifica_si_pierde_cedula(self):
        self.ag.actualizar("tengo 25 años, cédula, curso, teórico, práctico, médico y pago")
        self.ag.actualizar("perdí la cédula")
        self.assertEqual(self.ag.plan[0].nombre, "tramitar_cedula")

    # ---- percepción ---------------------------------------------------
    def test_percepcion_negacion_con_ni(self):
        agregar, quitar, _ = percibir("no tengo cédula ni curso")
        self.assertEqual(quitar, {"cedula", "curso"})
        self.assertEqual(agregar, set())

    def test_percepcion_positiva(self):
        agregar, quitar, edad = percibir("tengo 25 años y aprobé el teórico")
        self.assertEqual(edad, 25)
        self.assertEqual(agregar, {"teorico"})

    def test_percepcion_negacion_compartida_con_y(self):
        agregar, quitar, _ = percibir("no tengo cédula y curso")
        self.assertEqual(quitar, {"cedula", "curso"})
        self.assertEqual(agregar, set())
        agregar, quitar, _ = percibir("no tengo cédula y aprobé el curso")   # el verbo reinicia la negación
        self.assertEqual((agregar, quitar), ({"curso"}, {"cedula"}))

    def test_percepcion_mayor_de_edad_sin_cifra(self):
        self.assertGreaterEqual(percibir("soy mayor de edad")[2], 18)
        self.assertLess(percibir("soy menor de edad")[2], 18)

    def test_percepcion_edad_ignora_numero_de_cedula(self):
        self.assertEqual(percibir("mi cédula 4567890 y tengo 30 años")[2], 30)
        self.assertIsNone(percibir("mi cédula es 4567890")[2])

    # ---- algoritmo genético -------------------------------------------
    def test_ag_encuentra_optimo(self):
        todos = ["".join(b) for b in itertools.product("01", repeat=4)]
        mejor, _ = algoritmo_genetico()
        self.assertEqual(mejor, max(todos, key=aptitud))

    def test_ag_robusto_con_muchas_semillas(self):
        todos = ["".join(b) for b in itertools.product("01", repeat=4)]
        optimo = max(todos, key=aptitud)
        fallos = [s for s in range(300) if algoritmo_genetico(semilla=s)[0] != optimo]
        self.assertEqual(fallos, [])

    def test_ag_respeta_presupuesto(self):
        mejor, _ = algoritmo_genetico(presupuesto=650)
        a, c = decodificar(mejor)
        self.assertLessEqual(a[1] + c[1], 650)

    def test_ag_con_elitismo_no_empeora(self):
        _, hist = algoritmo_genetico()
        valores = [h[2] for h in hist]
        self.assertEqual(valores, sorted(valores))


def pruebas():
    unittest.main(argv=["pruebas"], verbosity=2, exit=True, module=sys.modules[__name__])


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    modo = sys.argv[1] if len(sys.argv) > 1 else "chat"
    {"chat": chat, "escenarios": escenarios, "pruebas": pruebas}.get(modo, chat)()
