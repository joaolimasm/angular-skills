#!/usr/bin/env python3
"""
Ball vs. line proof (top‑down geometry)

Como funciona (resumo):
1) Carrega um frame (imagem ou um frame de vídeo).
2) Você clica 4 pontos de uma região plana da quadra (qualquer quadrilátero
   que represente um retângulo no mundo real – por exemplo, um pedaço da quadra),
   para retificar a perspectiva (homografia -> vista de cima).
3) Na imagem retificada, você clica:
   a) dois pontos nas bordas externa e interna da linha para medir a largura
      (usada para calibrar pixels→cm);
   b) dois pontos ao longo da borda EXTERNA da linha, próximos da bola
      (definem a reta de referência);
   c) o ponto de CONTATO da bola com o chão (projete mentalmente a esfera e
      clique no ponto do piso imediatamente abaixo da bola – normalmente é
      o ponto mais baixo do borrão da bola, onde "encosta" no piso).
4) O script converte tudo para centímetros usando a largura oficial da linha
   (padrão: futsal 8 cm), calcula a distância perpendicular do centro projetado
   da bola (ponto de contato) até a borda externa e compara com o raio oficial
   da bola. Se d <= R, então parte da bola está sobre a linha (dentro).
5) Gera uma imagem com: linha de referência, perpendicular, círculo de raio R
   centrado no ponto de contato (projeção vertical do centro), textos e o
   veredito.

Obs. importantes:
- A homografia só é válida para pontos do plano do piso. Por isso, pedimos o
  PONTO DE CONTATO (que está no plano) e não o centro 3D da bola.
- O raio usado é o real (cm). Precisamos da escala: pixels por cm via largura
  da linha. Para futsal, o padrão é 8 cm; você pode ajustar via argumento.

Uso:
  python tools/ball_line_proof.py --image caminho/para/frame.jpg \
         [--ball-radius-cm 10.4] [--line-width-cm 8] [--out out.png]

Ou com vídeo:
  python tools/ball_line_proof.py --video jogo.mp4 --time 12.45 \
         [--ball-radius-cm 10.4] [--line-width-cm 8] [--out out.png]

Requisitos: opencv-python, numpy, matplotlib
"""
from __future__ import annotations

import argparse
import math
import sys
from typing import List, Tuple, Optional

import cv2
import numpy as np
import matplotlib.pyplot as plt

Point = Tuple[float, float]


def _read_frame(args: argparse.Namespace) -> np.ndarray:
    if args.image:
        img = cv2.imread(args.image, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Não consegui abrir a imagem: {args.image}")
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise FileNotFoundError(f"Não consegui abrir o vídeo: {args.video}")
    # tempo em segundos
    t = args.time if args.time is not None else 0.0
    cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000.0)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError("Não consegui ler o frame do vídeo no tempo informado.")
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def _order_quad(points: np.ndarray) -> np.ndarray:
    # Ordena 4 pontos em: top-left, top-right, bottom-right, bottom-left
    pts = points.astype(np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(diff)]
    bl = pts[np.argmax(diff)]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def _warp_topdown(image: np.ndarray, quad: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    ordered = _order_quad(quad)
    (tl, tr, br, bl) = ordered
    widthA = np.linalg.norm(br - bl)
    widthB = np.linalg.norm(tr - tl)
    maxW = int(round(max(widthA, widthB)))
    heightA = np.linalg.norm(tr - br)
    heightB = np.linalg.norm(tl - bl)
    maxH = int(round(max(heightA, heightB)))

    dst = np.array(
        [[0, 0], [maxW - 1, 0], [maxW - 1, maxH - 1], [0, maxH - 1]],
        dtype=np.float32,
    )
    H = cv2.getPerspectiveTransform(ordered, dst)
    warped = cv2.warpPerspective(image, H, (maxW, maxH))
    return warped, H


def _ginput_points(ax, n: int, title: str) -> List[Point]:
    ax.set_title(title)
    plt.draw()
    pts = plt.ginput(n, timeout=0)
    if len(pts) != n:
        raise RuntimeError("Número de pontos clicados diferente do esperado.")
    return [(float(x), float(y)) for (x, y) in pts]


def _distance_point_to_line(point: np.ndarray, line_p1: np.ndarray, line_p2: np.ndarray) -> float:
    # Distância euclidiana ponto→reta (reta infinita) no mesmo plano
    p = point
    a = line_p1
    b = line_p2
    num = np.abs(np.cross(b - a, a - p))
    den = np.linalg.norm(b - a)
    if den == 0:
        return float("inf")
    return num / den


def _draw_infinite_line(img: np.ndarray, p1: Point, p2: Point, color=(255, 0, 0), thickness=2):
    h, w = img.shape[:2]
    a = np.array(p1, dtype=float)
    b = np.array(p2, dtype=float)
    direction = b - a
    if np.linalg.norm(direction) < 1e-6:
        return
    direction = direction / np.linalg.norm(direction)
    # extend both ways beyond image bounds
    far1 = a - direction * 20000
    far2 = a + direction * 20000
    far1 = (int(round(far1[0])), int(round(far1[1])))
    far2 = (int(round(far2[0])), int(round(far2[1])))
    cv2.line(img, far1, far2, color, thickness, cv2.LINE_AA)


def main():
    parser = argparse.ArgumentParser(description="Prova geométrica se a bola tocou a linha (com figuras)")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--image", type=str, help="Caminho da imagem (frame)")
    src.add_argument("--video", type=str, help="Caminho do vídeo")
    parser.add_argument("--time", type=float, default=None, help="Tempo no vídeo (segundos)")
    parser.add_argument("--ball-radius-cm", type=float, default=10.4, help="Raio da bola (cm). Futsal ~10.4 cm")
    parser.add_argument("--line-width-cm", type=float, default=8.0, help="Largura da linha (cm). Futsal = 8 cm")
    parser.add_argument("--out", type=str, default="ball_line_proof.png", help="Arquivo de saída (PNG)")

    args = parser.parse_args()

    frame = _read_frame(args)

    # Passo 1: selecionar quadrilátero do piso
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(frame)
    ax.axis("off")
    quad = _ginput_points(
        ax,
        4,
        title=(
            "Clique 4 cantos de uma ÁREA RETANGULAR do PISO (ordem livre).\n"
            "Evite paredes/objetos. Pressione Enter após os cliques."
        ),
    )
    plt.close(fig)

    warped, H = _warp_topdown(frame, np.array(quad, dtype=np.float32))

    # Passo 2: na imagem retificada, coletar: largura da linha, direção da borda externa e ponto de contato da bola
    fig2, ax2 = plt.subplots(figsize=(10, 8))
    ax2.imshow(warped)
    ax2.axis("off")

    edge_pts = _ginput_points(
        ax2,
        2,
        title=(
            "Na IMAGEM RETIFICADA: clique em dois pontos nas bordas da MESMA linha,\n"
            "um na borda EXTERNA e outro na borda INTERNA (perpendicular à linha)."
        ),
    )

    line_px = float(np.linalg.norm(np.array(edge_pts[0]) - np.array(edge_pts[1])))
    if line_px <= 0:
        raise RuntimeError("Largura de linha inválida medida.")
    px_per_cm = line_px / float(args.line_width_cm)

    edge_dir_pts = _ginput_points(
        ax2,
        2,
        title=(
            "Agora clique em DOIS pontos ao longo da BORDA EXTERNA da linha (perto da bola)."
        ),
    )

    ball_contact_pt = _ginput_points(
        ax2,
        1,
        title=(
            "Por fim, clique no PONTO DE CONTATO da bola com o piso (ponto imediatamente\n"
            "abaixo da bola). Pressione Enter para confirmar."
        ),
    )[0]

    plt.close(fig2)

    # Cálculos no plano retificado (métrica consistente)
    p1 = np.array(edge_dir_pts[0], dtype=float)
    p2 = np.array(edge_dir_pts[1], dtype=float)
    p_ball = np.array(ball_contact_pt, dtype=float)

    d_px = _distance_point_to_line(p_ball, p1, p2)
    d_cm = d_px / px_per_cm
    R_cm = float(args.ball_radius_cm)
    margin_cm = R_cm - d_cm
    inside = margin_cm >= 0.0

    # Desenho do resultado
    vis = warped.copy()
    # Linha externa (infinita)
    _draw_infinite_line(vis, tuple(p1), tuple(p2), color=(255, 0, 0), thickness=2)
    # Perpendicular do ponto até a linha
    # Construir ponto projetado na reta
    ap = p_ball - p1
    ab = p2 - p1
    ab_unit = ab / np.linalg.norm(ab)
    proj_len = np.dot(ap, ab_unit)
    p_proj = p1 + proj_len * ab_unit

    cv2.line(
        vis,
        (int(round(p_ball[0])), int(round(p_ball[1]))),
        (int(round(p_proj[0])), int(round(p_proj[1]))),
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )

    # Círculo de raio R (em pixels) centrado no ponto de contato (projeção vertical do centro)
    R_px = int(round(R_cm * px_per_cm))
    cv2.circle(vis, (int(round(p_ball[0])), int(round(p_ball[1]))), R_px, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.circle(vis, (int(round(p_ball[0])), int(round(p_ball[1]))), 4, (0, 255, 0), -1, cv2.LINE_AA)

    # Texto
    verdict = "DENTRO (tocou a linha)" if inside else "FORA (não tocou)"
    color = (0, 200, 0) if inside else (0, 0, 255)

    text1 = f"d = {d_cm:.2f} cm, R = {R_cm:.2f} cm, margem = {margin_cm:.2f} cm"
    text2 = f"Veredito: {verdict}"

    def put_text(img, txt, org_y):
        cv2.putText(
            img,
            txt,
            (20, org_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 0),
            4,
            cv2.LINE_AA,
        )
        cv2.putText(
            img,
            txt,
            (20, org_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            color,
            2,
            cv2.LINE_AA,
        )

    put_text(vis, text1, 35)
    put_text(vis, text2, 70)

    # Mostrar e salvar
    out_bgr = cv2.cvtColor(vis, cv2.COLOR_RGB2BGR)
    cv2.imwrite(args.out, out_bgr)

    # Preview em janela matplotlib (não bloqueante)
    plt.figure(figsize=(10, 8))
    plt.imshow(vis)
    plt.axis('off')
    plt.title(text2 + "\n" + text1)
    plt.show(block=False)

    print("\nResultado:")
    print(f" - Distância ponto→borda externa: {d_cm:.2f} cm")
    print(f" - Raio da bola: {R_cm:.2f} cm")
    print(f" - Margem (R - d): {margin_cm:.2f} cm => {'DENTRO' if inside else 'FORA'}")
    print(f"Figura com linhas salva em: {args.out}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"Erro: {e}")
        sys.exit(1)
