import argparse
import os
from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np


Point = Tuple[float, float]


@dataclass
class SelectionState:
    floor_points: List[Point]
    line_edge_points: List[Point]  # two points along the SAME border of the stripe
    line_width_point: List[Point]  # one point lying on the opposite border (to measure width)
    ball_contact_point: List[Point]
    stage: str


INSTRUCTIONS = (
    "\nControles (janela interativa):\n"
    "- Clique 4 pontos do piso (um retângulo no chão que esteja no mesmo plano da linha).\n"
    "  Dica: clique no sentido horário: canto superior esquerdo, superior direito, inferior direito, inferior esquerdo.\n"
    "- Clique 2 pontos ao longo da BORDA EXTERNA da faixa (a mesma borda).\n"
    "- Clique 1 ponto sobre a outra borda paralela (serve para medir a largura da faixa).\n"
    "- Clique 1 ponto no CONTATO da bola com o chão (o ponto mais baixo visível da bola).\n"
    "Teclas: r = resetar tudo, u = desfazer último clique, q/Enter = finalizar quando todos pontos estiverem escolhidos.\n"
)


def order_floor_points(pts: np.ndarray) -> np.ndarray:
    # Ordena pontos como tl, tr, br, bl
    # Aceita qualquer ordem aproximada e utiliza soma/diferença para ordenar
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]  # topo-esquerda
    rect[2] = pts[np.argmax(s)]  # baixo-direita

    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]  # topo-direita
    rect[3] = pts[np.argmax(diff)]  # baixo-esquerda
    return rect


def compute_destination_size(rect: np.ndarray) -> Tuple[int, int]:
    (tl, tr, br, bl) = rect
    width_top = np.linalg.norm(tr - tl)
    width_bottom = np.linalg.norm(br - bl)
    height_right = np.linalg.norm(br - tr)
    height_left = np.linalg.norm(bl - tl)
    width = int(round(max(width_top, width_bottom)))
    height = int(round(max(height_left, height_right)))
    width = max(width, 600)
    height = max(height, 400)
    return width, height


def perspective_warp(image: np.ndarray, src_pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rect = order_floor_points(src_pts)
    W, H = compute_destination_size(rect)
    dst = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], dtype="float32")
    Hmat = cv2.getPerspectiveTransform(rect.astype(np.float32), dst)
    warped = cv2.warpPerspective(image, Hmat, (W, H))
    Hinv = np.linalg.inv(Hmat)
    return warped, Hmat, Hinv


def transform_points(H: np.ndarray, pts: List[Point]) -> np.ndarray:
    if len(pts) == 0:
        return np.zeros((0, 2))
    pts_np = np.array(pts, dtype=np.float32)
    pts_h = cv2.convertPointsToHomogeneous(pts_np)[:, 0, :]
    out = (H @ pts_h.T).T
    out = out[:, :2] / out[:, 2:3]
    return out


def signed_point_line_distance(P: np.ndarray, A: np.ndarray, B: np.ndarray) -> float:
    # Distância com sinal do ponto P à linha AB (positiva de um lado, negativa do outro)
    x0, y0 = P
    x1, y1 = A
    x2, y2 = B
    num = (y2 - y1) * x0 - (x2 - x1) * y0 + x2 * y1 - y2 * x1
    den = np.hypot(y2 - y1, x2 - x1)
    if den == 0:
        return 0.0
    return num / den


def line_box_intersections(A: np.ndarray, B: np.ndarray, W: int, H: int) -> Tuple[Point, Point]:
    # Encontra interseções da linha infinita AB com a caixa [0,W]x[0,H]
    x1, y1 = A
    x2, y2 = B
    dx, dy = x2 - x1, y2 - y1

    candidates = []
    eps = 1e-9

    # Interseção com x = 0 e x = W-1
    for x in [0, W - 1]:
        if abs(dx) < eps:
            continue
        t = (x - x1) / dx
        y = y1 + t * dy
        if 0 <= y <= H - 1:
            candidates.append((x, y))

    # Interseção com y = 0 e y = H-1
    for y in [0, H - 1]:
        if abs(dy) < eps:
            continue
        t = (y - y1) / dy
        x = x1 + t * dx
        if 0 <= x <= W - 1:
            candidates.append((x, y))

    if len(candidates) < 2:
        # linha pode estar totalmente fora; use endpoints estendidos
        return (x1, y1), (x2, y2)

    # Pegue dois pontos mais distantes
    pts = np.array(candidates, dtype=np.float32)
    dists = np.sum((pts[None, :, :] - pts[:, None, :]) ** 2, axis=2)
    i, j = np.unravel_index(np.argmax(dists), dists.shape)
    return tuple(pts[i]), tuple(pts[j])


def draw_parallel_lines(img: np.ndarray, A: np.ndarray, B: np.ndarray, width: float, color=(0, 255, 0), thickness=2) -> None:
    W, H = img.shape[1], img.shape[0]
    AB = B - A
    n = np.array([AB[1], -AB[0]], dtype=np.float32)
    n_norm = n / (np.linalg.norm(n) + 1e-9)
    A2 = A + n_norm * width
    B2 = B + n_norm * width

    p1, p2 = line_box_intersections(A, B, W, H)
    q1, q2 = line_box_intersections(A2, B2, W, H)

    cv2.line(img, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), color, thickness)
    cv2.line(img, (int(q1[0]), int(q1[1])), (int(q2[0]), int(q2[1])), color, thickness)


def overlay_proof(original: np.ndarray,
                  warped: np.ndarray,
                  H: np.ndarray,
                  A: np.ndarray,
                  B: np.ndarray,
                  C: np.ndarray,
                  P: np.ndarray,
                  tolerance_px: float = 2.0) -> Tuple[np.ndarray, np.ndarray, dict]:
    W, Hh = warped.shape[1], warped.shape[0]
    width = abs(signed_point_line_distance(C, A, B))
    dP = signed_point_line_distance(P, A, B)
    d_abs = abs(dP)

    # Condição: ponto entre as duas bordas
    same_side = np.sign(dP) == np.sign(signed_point_line_distance(C, A, B))
    touched = same_side and (d_abs <= width + tolerance_px)

    # Desenhar no warped
    warped_draw = warped.copy()
    draw_parallel_lines(warped_draw, A, B, width, color=(0, 255, 0), thickness=2)

    # Projeção ortogonal de P sobre AB
    AB = B - A
    t = np.dot(P - A, AB) / (np.dot(AB, AB) + 1e-9)
    proj = A + t * AB

    cv2.circle(warped_draw, (int(P[0]), int(P[1])), 6, (0, 0, 255), -1)
    cv2.line(warped_draw, (int(P[0]), int(P[1])), (int(proj[0]), int(proj[1])), (0, 0, 255), 2)

    txt = f"distância ao bordo: {d_abs:.1f}px  largura da faixa: {width:.1f}px"
    cv2.putText(warped_draw, txt, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    verdict = "TOCOU A LINHA" if touched else "NAO TOCOU"
    color = (0, 200, 0) if touched else (0, 0, 255)
    cv2.putText(warped_draw, verdict, (10, 55), cv2.FONT_HERSHEY_DUPLEX, 0.9, color, 2)

    # Desenhar no original (fazendo o caminho inverso de alguns pontos da linha)
    Hinv = np.linalg.inv(H)

    def warp_back(pt: np.ndarray) -> np.ndarray:
        p = np.array([[pt[0], pt[1], 1.0]], dtype=np.float32).T
        q = Hinv @ p
        q = q[:2] / q[2]
        return q[:, 0]

    # Gere 2 pontos grandes da linha e da paralela e projete de volta
    p1, p2 = line_box_intersections(A, B, W, Hh)
    AB2_A = A + (B - A)
    # paralela deslocada por width
    n = np.array([AB[1], -AB[0]], dtype=np.float32)
    n_norm = n / (np.linalg.norm(n) + 1e-9)
    A_off = A + n_norm * width
    B_off = B + n_norm * width
    q1, q2 = line_box_intersections(A_off, B_off, W, Hh)

    o = original.copy()
    P_back = warp_back(P)
    proj_back = warp_back(proj)
    p1b, p2b = warp_back(np.array(p1)), warp_back(np.array(p2))
    q1b, q2b = warp_back(np.array(q1)), warp_back(np.array(q2))

    cv2.line(o, (int(p1b[0]), int(p1b[1])), (int(p2b[0]), int(p2b[1])), (0, 255, 0), 2)
    cv2.line(o, (int(q1b[0]), int(q1b[1])), (int(q2b[0]), int(q2b[1])), (0, 255, 0), 2)
    cv2.circle(o, (int(P_back[0]), int(P_back[1])), 6, (0, 0, 255), -1)
    cv2.line(o, (int(P_back[0]), int(P_back[1])), (int(proj_back[0]), int(proj_back[1])), (0, 0, 255), 2)
    cv2.putText(o, verdict, (15, 35), cv2.FONT_HERSHEY_DUPLEX, 1.0, color, 2)

    info = {
        "distance_to_edge_px": float(d_abs),
        "stripe_width_px": float(width),
        "touched": bool(touched),
    }
    return o, warped_draw, info


def interactive_collect(image: np.ndarray) -> SelectionState:
    h, w = image.shape[:2]
    state = SelectionState([], [], [], [], stage="floor")
    win = "Seleção - siga o texto do terminal"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, min(1200, w), min(800, h))

    def draw_overlay(img: np.ndarray) -> np.ndarray:
        out = img.copy()
        # piso
        for p in state.floor_points:
            cv2.circle(out, (int(p[0]), int(p[1])), 6, (0, 255, 255), -1)
        if len(state.floor_points) == 4:
            pts = np.array(state.floor_points, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(out, [pts], True, (0, 255, 255), 2)
        # linha (borda + largura)
        if len(state.line_edge_points) >= 1:
            for p in state.line_edge_points:
                cv2.circle(out, (int(p[0]), int(p[1])), 6, (0, 255, 0), -1)
        if len(state.line_edge_points) == 2:
            cv2.line(out,
                     (int(state.line_edge_points[0][0]), int(state.line_edge_points[0][1])),
                     (int(state.line_edge_points[1][0]), int(state.line_edge_points[1][1])),
                     (0, 255, 0), 2)
        if len(state.line_width_point) == 1 and len(state.line_edge_points) == 2:
            p = state.line_width_point[0]
            cv2.circle(out, (int(p[0]), int(p[1])), 6, (0, 165, 255), -1)
        # bola
        if len(state.ball_contact_point) == 1:
            p = state.ball_contact_point[0]
            cv2.circle(out, (int(p[0]), int(p[1])), 7, (0, 0, 255), -1)
        return out

    print(INSTRUCTIONS)

    def on_mouse(event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if state.stage == "floor":
            if len(state.floor_points) < 4:
                state.floor_points.append((x, y))
                if len(state.floor_points) == 4:
                    state.stage = "line"
        elif state.stage == "line":
            if len(state.line_edge_points) < 2:
                state.line_edge_points.append((x, y))
            elif len(state.line_width_point) < 1:
                state.line_width_point.append((x, y))
                state.stage = "ball"
        elif state.stage == "ball":
            if len(state.ball_contact_point) < 1:
                state.ball_contact_point.append((x, y))
        
    cv2.setMouseCallback(win, on_mouse)
    while True:
        canvas = draw_overlay(image)
        stage_txt = f"Etapa: {state.stage} | piso:{len(state.floor_points)}/4 linha:{len(state.line_edge_points) + len(state.line_width_point)}/3 bola:{len(state.ball_contact_point)}/1"
        cv2.putText(canvas, stage_txt, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow(win, canvas)
        key = cv2.waitKey(30) & 0xFF
        if key in (13, 10, ord('q')):
            if len(state.floor_points) == 4 and len(state.line_edge_points) == 2 and len(state.line_width_point) == 1 and len(state.ball_contact_point) == 1:
                break
        if key == ord('r'):
            state = SelectionState([], [], [], [], stage="floor")
        if key == ord('u'):
            # desfazer
            if state.stage == "ball" and state.ball_contact_point:
                state.ball_contact_point.pop()
            elif state.stage == "line":
                if state.line_width_point:
                    state.line_width_point.pop()
                elif state.line_edge_points:
                    state.line_edge_points.pop()
                else:
                    state.stage = "floor"
            elif state.stage == "floor" and state.floor_points:
                state.floor_points.pop()
        
    cv2.destroyWindow(win)
    return state


def extract_frame_from_video(video_path: str, time_sec: float) -> np.ndarray:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Não foi possível abrir o vídeo: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_idx = int(round(time_sec * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError("Não foi possível ler o frame desejado do vídeo.")
    return frame


def main():
    parser = argparse.ArgumentParser(description="Prova geométrica se a bola tocou a linha (com retificação de perspectiva)")
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--image", type=str, help="Caminho de uma imagem (frame)")
    g.add_argument("--video", type=str, help="Caminho de um vídeo (usa --time)")
    parser.add_argument("--time", type=float, default=0.0, help="Tempo no vídeo em segundos para o frame")
    parser.add_argument("--tol", type=float, default=2.0, help="Tolerância em pixels na decisão (retificado)")
    parser.add_argument("--outdir", type=str, default="analysis/output", help="Diretório de saída para as provas")

    args = parser.parse_args()

    if args.image:
        img = cv2.imread(args.image)
        if img is None:
            raise FileNotFoundError(f"Imagem não encontrada: {args.image}")
    else:
        img = extract_frame_from_video(args.video, args.time)

    state = interactive_collect(img)

    src_pts = np.array(state.floor_points, dtype=np.float32)
    warped, H, Hinv = perspective_warp(img, src_pts)

    # Transformar pontos para o plano retificado
    edge_pts = transform_points(H, state.line_edge_points)
    width_pt = transform_points(H, state.line_width_point)
    ball_pt = transform_points(H, state.ball_contact_point)

    A, B = edge_pts[0], edge_pts[1]
    C = width_pt[0]
    P = ball_pt[0]

    orig_proof, warped_proof, info = overlay_proof(img, warped, H, A, B, C, P, tolerance_px=args.tol)

    os.makedirs(args.outdir, exist_ok=True)
    out1 = os.path.join(args.outdir, "01_original_prova.png")
    out2 = os.path.join(args.outdir, "02_plano_retificado_prova.png")
    cv2.imwrite(out1, orig_proof)
    cv2.imwrite(out2, warped_proof)

    verdict = "TOCOU A LINHA" if info["touched"] else "NAO TOCOU"
    print("\nResultado:")
    print(f"- {verdict}")
    print(f"- distância até a borda: {info['distance_to_edge_px']:.1f} px")
    print(f"- largura da faixa:      {info['stripe_width_px']:.1f} px")
    print(f"Imagens salvas em: {args.outdir}")


if __name__ == "__main__":
    main()
