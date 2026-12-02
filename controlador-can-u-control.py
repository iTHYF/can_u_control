import asyncio
import os
import time

import numpy as np
import websockets

# parametros
DT = 0.01
H = 210
RAIO_ALVO = 0.10
CREDITO_BONUS = 90
CUSTO_ESPERA = H + 60
CUSTO_MORTE = 30_000
N_TUBO = 15
N_RISCO = 120
REC_LIM, REC_N = 2.5, 401
ARQUIVO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "regioes_recuperaveis.npz")


# dinamicas das 16 fases (mesmas equacoes do jogo)
def q(v):
    return np.select([v > 2, v > 0, v < -2, v < 0], [4.0, 2.0, -4.0, -2.0], 0.0)


def chaveado_4(x, y, u):
    s = np.where(-1.582 * x + 18.467 * y > 0, 1, -1) * 6.3795 * u
    return (7.578 * x - 19.796 * y + 0.1005 * s) / 6, (17.454 * x - 3.35 * y - 2.16 * s) / 6


DIN = [
    lambda x, y, u: (-5.2 * x + 2.5 * y + 3.2 * u, -9 * x - 0.8 * y + 5 * u),
    lambda x, y, u: (5 * y, -0.9 * y - 9 * x + 5 * u),
    lambda x, y, u: (2 * y - 1.2 * x, -0.4 * y + 3.6 * x - 5 * u),
    lambda x, y, u: (x - 0.4 * y + 0.6 * u, 1.8 * x + 0.2 * y - 5 * u),
    lambda x, y, u: (3 * y + u, -3 * np.sin(8 * x) - y),
    lambda x, y, u: (2 * y - 2 * x + np.arctan(4 * x) + 2 * u, 2 * x - 2 * y),
    lambda x, y, u: (3 * x * (0.5 * x + 1.5 * y) + 2 * u, 3 * (x - y) + u * u),
    lambda x, y, u: (-(x - 0.7) * (x + 0.7) / 0.1 + 5 * u, -y + 2 * u),
    lambda x, y, u: ((10 * y + 2.5 * u + np.where(x > y, 3, -3)) / 3, (-5 * x - 5 * y + 4 * u) / 3),
    lambda x, y, u: (-y, -0.25 * x + np.where(x > 0, 2, -2) * u),
    lambda x, y, u: (-2.5 * y, np.where(x < y, 10 * x + 4 + 5 * u, 10 * x - 4 - 5 * u) / 4),
    chaveado_4,
    lambda x, y, u: (np.where(10 * y + 2.5 * u > 0, 0.8, -0.8), np.where(-5 * x - 5 * y + 4 * u > 0, 0.8, -0.8)),
    lambda x, y, u: (q(-10 * y) / 5, q(10 * x + 5 * u) / 5),
    lambda x, y, u: (q(10 * y) / 5, q(10 * x + 10 * u) / 5),
    lambda x, y, u: (np.where(10 * y + 5 * u > 0, 0.4, -0.4), np.where(-9.8 * np.sin(10 * x) - 10 * y > 0, 0.4, -0.4)),
]


def passo(f, x, y, u):
    vx, vy = f(x, y, u)
    return np.clip(x + DT * vx, -100, 100), np.clip(y + DT * vy, -100, 100)


# regiao recuperavel: pontos de onde da pra voltar pra tela sem ir pro infinito
def erodir(A, vezes):
    for _ in range(vezes):
        B = A.copy()
        B[1:] &= A[:-1]
        B[:-1] &= A[1:]
        B[:, 1:] &= A[:, :-1]
        B[:, :-1] &= A[:, 1:]
        B[[0, -1]] = False
        B[:, [0, -1]] = False
        A = B
    return A


def regiao_recuperavel(f, n=REC_N, lim=REC_LIM):
    g = np.linspace(-lim, lim, n)
    X, Y = np.meshgrid(g, g, indexing="ij")
    destinos = []
    for u in np.linspace(-1, 1, 11):
        x, y = X, Y
        for _ in range(10):
            x, y = passo(f, x, y, u)
        fx, fy = (x + lim) * (n - 1) / (2 * lim), (y + lim) * (n - 1) / (2 * lim)
        dentro = (fx >= 0) & (fx <= n - 1) & (fy >= 0) & (fy <= n - 1)
        fx, fy = np.clip(fx, 0, n - 1), np.clip(fy, 0, n - 1)
        destinos.append((dentro, *(a.astype(int) for a in (np.floor(fx), np.ceil(fx), np.floor(fy), np.ceil(fy)))))

    def algum_u_leva_para(C):
        ok = np.zeros_like(C)
        for d, i0, i1, j0, j1 in destinos:
            ok |= d & C[i0, j0] & C[i1, j0] & C[i0, j1] & C[i1, j1]
        return ok

    V = np.ones((n, n), bool)
    while not np.array_equal(V, novo := V & algum_u_leva_para(V)):
        V = novo
    C = V & (np.abs(X) <= 0.95) & (np.abs(Y) <= 0.95)
    while not np.array_equal(C, novo := C | (V & algum_u_leva_para(C))):
        C = novo
    return erodir(C, 3)


def carregar_regioes():
    try:
        z = np.load(ARQUIVO)
        return [z[str(i)] for i in range(16)]
    except (OSError, KeyError):
        print("Calculando as regioes recuperaveis (so na primeira vez, ~30 s)...")
        R = [regiao_recuperavel(f) for f in DIN]
        np.savez_compressed(ARQUIVO, **{str(i): r for i, r in enumerate(R)})
        return R


def em_rec(R, X, Y):
    i = np.rint((X + REC_LIM) * (REC_N - 1) / (2 * REC_LIM)).astype(int)
    j = np.rint((Y + REC_LIM) * (REC_N - 1) / (2 * REC_LIM)).astype(int)
    ok = (i >= 0) & (i < REC_N) & (j >= 0) & (j < REC_N)
    return ok & R[np.clip(i, 0, REC_N - 1), np.clip(j, 0, REC_N - 1)]


# planos candidatos: joystick num valor, depois troca pra outro (e alguns com 2 trocas)
def montar_planos():
    planos = []
    for a in np.linspace(-1, 1, 11):
        for t in (12, 30, 60, 105):
            for b in (-1, -0.5, 0, 0.5, 1):
                planos.append(np.r_[np.full(t, a), np.full(H - t, b)])
    for a in (-1, 1):
        for t1, t2 in ((15, 40), (15, 75), (15, 120), (40, 75), (40, 120), (75, 120)):
            planos.append(np.r_[np.full(t1, a), np.full(t2 - t1, -a), np.full(H - t2, a)])
    return np.unique(np.round(planos, 6), axis=0)


# simula todos os planos ao mesmo tempo com o euler do jogo
def simular(f, x0, y0, U):
    UT = np.ascontiguousarray(U.T)
    XT, YT = np.empty((H + 1, len(U))), np.empty((H + 1, len(U)))
    XT[0], YT[0] = x0, y0
    for k in range(H):
        XT[k + 1], YT[k + 1] = passo(f, XT[k], YT[k], UT[k])
    return XT, YT


class Controlador:
    def __init__(self):
        self.R = carregar_regioes()
        self.R2 = [erodir(r, 8) for r in self.R]
        self.planos = montar_planos()
        self.tubo = 0.137 + 0.0065 * (np.arange(1, N_TUBO + 1) + 1)
        self.kr = np.arange(N_TUBO + 1, N_RISCO + 1)
        s = np.interp(self.kr + 1, [0, 5, 15, 30, 60, 90], [0.001, 0.013, 0.042, 0.087, 0.151, 0.196])
        self.ra, self.rb = 0.137 ** 2 / (2 * s * s), 1 / (2 * s * s)
        self.rng = np.random.default_rng()
        self.fase = None

    def reiniciar(self, fase):
        self.fase, self.u, self.plano, self.prev, self.t = fase, 0.0, None, None, None
        self.alvo_ant, self.v_alvo = None, np.zeros(2)
        self.bombas_ant, self.v_bombas = None, np.zeros((0, 2))

    @staticmethod
    def filtrar(pos, ant, vel, quadros):
        if ant is None or ant.shape != pos.shape:
            return np.zeros_like(pos)
        salto = np.abs(pos - ant).sum(axis=-1, keepdims=True) > 0.08
        return np.where(salto, 0, 0.85 * vel + 0.15 * (pos - ant) / quadros)

    def decidir(self, info):
        n = (info["land"] - 1) * 4 + info["level"] - 1
        f, R = DIN[n], self.R[n]
        if (info["game"], n) != self.fase:
            self.reiniciar((info["game"], n))

        # estado estimado: previsao do modelo presa na faixa do arredondamento do jogo
        m = np.array(info["jogador"], float)
        est = m if self.prev is None else np.clip(self.prev, m - 0.005, m + 0.005)
        x0, y0 = passo(f, est[0], est[1], self.u)
        self.prev = np.array([x0, y0])

        # velocidade do alvo e das bombas (media movel) e previsao das posicoes futuras
        quadros = 1.0 if self.t is None else max((info["t"] - self.t) * 60, 1.0)
        self.t = info["t"]
        alvo = np.array(info["alvo"], float)
        bombas = np.array(info["bombas"], float).reshape(-1, 2)
        self.v_alvo = self.filtrar(alvo, self.alvo_ant, self.v_alvo, quadros)
        self.v_bombas = self.filtrar(bombas, self.bombas_ant, self.v_bombas, quadros)
        self.alvo_ant, self.bombas_ant = alvo, bombas
        fator = 0.95 * (1 - 0.95 ** np.arange(H + 1)) / 0.05
        G = np.clip(alvo + fator[:, None] * self.v_alvo, -1, 1)

        # simula os planos (biblioteca + plano anterior com variacoes)
        U = self.planos
        if self.plano is not None:
            desl = np.r_[self.plano[1:], self.plano[-1]]
            ruido = 0.3 * np.cumsum(self.rng.standard_normal((32, H)), axis=1) / np.sqrt(np.arange(1, H + 1))
            U = np.vstack([U, desl, np.clip(desl + ruido, -1, 1)])
        XT, YT = simular(f, x0, y0, U)

        # quando cada plano pega o alvo
        dist = np.hypot(XT - G[:, :1], YT - G[:, 1:])
        toque = dist[1:] < RAIO_ALVO
        acertou = toque.any(axis=0)
        k_fim = np.where(acertou, toque.argmax(axis=0) + 1, H)
        ativo = np.arange(1, H + 1)[:, None] <= k_fim

        # restricao: nunca sair da regiao recuperavel
        dentro = em_rec(R, XT[1:], YT[1:])
        rec_ok = (dentro | ~ativo).all(axis=0)
        frac_rec = (dentro & ativo).sum(axis=0) / ativo.sum(axis=0)
        borda = (~em_rec(self.R2[n], XT[1:], YT[1:]) & ativo).sum(axis=0)

        # bombas: tubo de pior caso (curto prazo) e probabilidade de morte (longo prazo)
        k_viol, folga, viver = np.full(len(U), N_TUBO + 1), np.full(len(U), 10.0), np.ones(len(U))
        for j in np.argsort(((bombas - m) ** 2).sum(axis=1))[:6]:
            bx, by = bombas[j]
            d = np.hypot(XT[1:N_TUBO + 1] - bx, YT[1:N_TUBO + 1] - by) - self.tubo[:, None]
            d = np.where(ativo[:N_TUBO], d, 10.0)
            k_viol = np.minimum(k_viol, np.where((d < 0).any(axis=0), (d < 0).argmax(axis=0) + 1, N_TUBO + 1))
            folga = np.minimum(folga, d.min(axis=0))
            c = np.clip(bombas[j] + fator[self.kr, None] * self.v_bombas[j], -1, 1)
            d2 = (XT[self.kr] - c[:, :1]) ** 2 + (YT[self.kr] - c[:, 1:]) ** 2
            p = np.minimum(1.0, self.ra[:, None] * np.exp(-d2 * self.rb[:, None]))
            viver *= 1 - np.where(ativo[self.kr - 1], p, 0).max(axis=0)

        # bonus pegos no caminho
        n_bonus = sum(((np.hypot(XT[1:] - bx, YT[1:] - by) < RAIO_ALVO) & ativo).any(axis=0) for bx, by in info["bonus"])

        # custo: tempo ate o alvo (ou espera) - bonus + risco de morte + andar na beira da regiao
        J = np.where(acertou, k_fim, CUSTO_ESPERA + 100 * dist[1:].mean(axis=0)) - CREDITO_BONUS * n_bonus
        J = J + CUSTO_MORTE * (1 - viver) + borda

        # escolhe o melhor plano seguro; se nenhum for seguro, o menos perigoso
        seguro = rec_ok & (k_viol > N_TUBO)
        if seguro.any():
            i = int(np.argmin(np.where(seguro, J, np.inf)))
        else:
            i = int(np.argmax(1e6 * frac_rec + 1e3 * folga + k_viol))
        self.plano, self.u = U[i], float(U[i, 0])
        return self.u


# comunicacao com o jogo
def ler_mensagem(msg):
    v = [float(p) for p in msg.split(",") if p.strip()]
    if len(v) < 7 or not (1 <= v[1] <= 4 and 1 <= v[2] <= 4):
        return None
    pares = list(zip(v[7::2], v[8::2]))
    corte = len(pares) - min(int(v[0]), len(pares))
    return {"game": int(v[0]), "land": int(v[1]), "level": int(v[2]), "jogador": v[3:5],
            "alvo": v[5:7], "bonus": pares[:corte], "bombas": pares[corte:]}


def servir(porta=6660):
    controlador = Controlador()

    async def atender(ws, path=None):
        print("Jogo conectado!")
        await ws.send("0.0")
        try:
            async for msg in ws:
                inicio = time.monotonic()
                info = ler_mensagem(msg)
                u = 0.0
                if info:
                    info["t"] = inicio
                    u = controlador.decidir(info)
                await asyncio.sleep(max(0.0, 1 / 60 - (time.monotonic() - inicio)))
                await ws.send(f"{u:.4f}")
        except websockets.ConnectionClosed:
            pass
        print("Jogo desconectado.")

    async def principal():
        async with websockets.serve(atender, "localhost", porta):
            print(f"Servidor rodando em ws://localhost:{porta}")
            await asyncio.Future()

    asyncio.run(principal())


if __name__ == "__main__":
    servir()
