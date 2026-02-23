# TP5 – Agent A2C Convolutionnel sur Atari
# Fichier unique, code simple et minimaliste pour bien comprendre chaque étape.
#
# Dépendances :
#   pip install gymnasium[atari] ale-py opencv-python torch matplotlib
#
# Utilisation :
#   python tp5.py
#
# Jeu choisi : ALE/Pong-v5  (modifiable via la variable ENV_NAME)

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import gymnasium as gym
import matplotlib.pyplot as plt
from collections import deque

# ────────────────────────────────────────────────────────────
# Hyperparamètres
# ────────────────────────────────────────────────────────────
ENV_NAME   = "ALE/Pong-v5"   # jeu Atari choisi
K          = 4               # nombre de frames empilées
IMG_SIZE   = 84              # taille de redimensionnement
T_ROLLOUT  = 20              # longueur du rollout
GAMMA      = 0.99            # facteur d'actualisation
LR         = 1e-4            # taux d'apprentissage Adam
CRITIC_COEF    = 0.5         # coefficient de la perte critique
MAX_GRAD_NORM  = 0.5         # norme maximale pour le gradient clipping
N_EPISODES = 500             # nombre d'épisodes d'entraînement

# ────────────────────────────────────────────────────────────
# 1. Prétraitement visuel (OpenCV)
# ────────────────────────────────────────────────────────────
def preprocess(obs):
    """Convertit une image RGB en un frame 84×84 normalisé [0,1]."""
    gray = cv2.cvtColor(obs, cv2.COLOR_RGB2GRAY)          # niveaux de gris
    resized = cv2.resize(gray, (IMG_SIZE, IMG_SIZE),
                         interpolation=cv2.INTER_AREA)    # 84×84
    normalized = resized.astype(np.float32) / 255.0       # normalisation [0,1]
    return normalized  # shape: (84, 84)


def reset_frame_stack(frame_stack, frame):
    """Remplit la pile avec K copies du même frame (début d'épisode)."""
    for _ in range(K):
        frame_stack.append(frame)


def make_state(frame_stack):
    """Empile K frames en un tenseur (1, K, 84, 84) prêt pour le réseau."""
    # frame_stack : deque de K tableaux (84, 84)
    state = np.stack(frame_stack, axis=0)   # (K, 84, 84)
    return torch.tensor(state, dtype=torch.float32).unsqueeze(0)  # (1, K, 84, 84)


# ────────────────────────────────────────────────────────────
# 2. Architecture du modèle A2C convolutionnel
# ────────────────────────────────────────────────────────────
class A2C(nn.Module):
    """Réseau partagé CNN + tête acteur + tête critique."""

    def __init__(self, n_actions):
        super().__init__()

        # Backbone CNN (inspiré de l'architecture Atari classique)
        self.cnn = nn.Sequential(
            nn.Conv2d(K, 32, kernel_size=8, stride=4),  # entrée : (K, 84, 84)
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
        )

        # Calcul de la taille de sortie du CNN
        with torch.no_grad():
            dummy = torch.zeros(1, K, IMG_SIZE, IMG_SIZE)
            cnn_out_size = self.cnn(dummy).shape[1]

        # Couche fully-connected partagée
        self.fc = nn.Sequential(
            nn.Linear(cnn_out_size, 512),
            nn.ReLU(),
        )

        # Tête acteur : logits sur les actions
        self.actor = nn.Linear(512, n_actions)

        # Tête critique : valeur scalaire V(s)
        self.critic = nn.Linear(512, 1)

    def forward(self, x):
        """x : (batch, K, 84, 84) → (logits, valeur)."""
        z = self.fc(self.cnn(x))
        logits = self.actor(z)          # (batch, n_actions)
        value = self.critic(z).squeeze(-1)  # (batch,)
        return logits, value


# ────────────────────────────────────────────────────────────
# 3. Collecte d'un rollout
# ────────────────────────────────────────────────────────────
def collect_rollout(env, model, frame_stack, device):
    """
    Collecte T_ROLLOUT transitions en interagissant avec l'environnement.
    Retourne les listes : states, actions, rewards, dones, values.
    Retourne aussi le prochain état (pour bootstrap) et un indicateur
    si l'épisode s'est terminé pendant le rollout.
    """
    states, actions, rewards, dones, values = [], [], [], [], []

    for _ in range(T_ROLLOUT):
        state_tensor = make_state(frame_stack).to(device)  # (1, K, 84, 84)

        with torch.no_grad():
            logits, value = model(state_tensor)

        # Échantillonnage de l'action
        dist = torch.distributions.Categorical(logits=logits[0])
        action = dist.sample().item()

        # Exécution dans l'environnement
        obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        states.append(state_tensor)
        actions.append(action)
        rewards.append(reward)
        dones.append(done)
        values.append(value.item())

        # Mise à jour de la pile de frames
        frame_stack.append(preprocess(obs))

        if done:
            obs, _ = env.reset()
            # Réinitialiser la pile avec la première obs du nouvel épisode
            reset_frame_stack(frame_stack, preprocess(obs))

    # Valeur bootstrap du dernier état
    next_state_tensor = make_state(frame_stack).to(device)
    with torch.no_grad():
        _, next_value = model(next_state_tensor)

    return states, actions, rewards, dones, values, next_value.item(), done


# ────────────────────────────────────────────────────────────
# 4. Calcul des retours avec bootstrap
# ────────────────────────────────────────────────────────────
def compute_returns(rewards, dones, values, next_value):
    """
    Calcule les retours Rt en remontant depuis la fin du rollout.
    Si l'épisode est terminé, on pose R_T = 0, sinon R_T = V(s_T).
    """
    T = len(rewards)
    returns = [0.0] * T

    # Bootstrap : valeur du dernier état (0 si épisode terminé)
    R = next_value if not dones[-1] else 0.0

    for t in reversed(range(T)):
        R = rewards[t] + GAMMA * (1.0 - dones[t]) * R
        returns[t] = R

    return returns


# ────────────────────────────────────────────────────────────
# 5. Mise à jour du modèle
# ────────────────────────────────────────────────────────────
def update(model, optimizer, states, actions, returns, values, device):
    """
    Calcule les pertes acteur et critique, puis met à jour les paramètres.
    """
    returns_t = torch.tensor(returns, dtype=torch.float32).to(device)
    values_t  = torch.tensor(values,  dtype=torch.float32).to(device)
    actions_t = torch.tensor(actions, dtype=torch.long).to(device)

    # Re-calcul des logits et valeurs pour le gradient
    states_cat = torch.cat(states, dim=0).to(device)  # (T, K, 84, 84)
    logits, value_preds = model(states_cat)

    dist = torch.distributions.Categorical(logits=logits)
    log_probs = dist.log_prob(actions_t)  # (T,)

    # Avantage (calculé à partir des valeurs collectées, pas re-estimées)
    advantage = returns_t - values_t

    # Pertes
    loss_actor  = -(log_probs * advantage.detach()).mean()
    loss_critic = F.mse_loss(value_preds, returns_t)
    loss_total  = loss_actor + CRITIC_COEF * loss_critic

    optimizer.zero_grad()
    loss_total.backward()
    nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
    optimizer.step()

    return loss_total.item()


# ────────────────────────────────────────────────────────────
# 6. Boucle d'entraînement principale
# ────────────────────────────────────────────────────────────
def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Appareil utilisé : {device}")

    env = gym.make(ENV_NAME)
    n_actions = env.action_space.n
    print(f"Jeu : {ENV_NAME}  –  Actions : {n_actions}")

    model = A2C(n_actions).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    episode_rewards = []   # récompense totale par épisode
    episode_reward  = 0.0

    # Initialisation de la pile de frames
    obs, _ = env.reset()
    reset_frame_stack(frame_stack := deque(maxlen=K), preprocess(obs))

    episode = 0
    total_steps = 0

    while episode < N_EPISODES:
        # Collecte d'un rollout
        states, actions, rewards, dones, values, next_value, _ = \
            collect_rollout(env, model, frame_stack, device)

        total_steps += len(rewards)

        # Mise à jour
        returns = compute_returns(rewards, dones, values, next_value)
        update(model, optimizer, states, actions, returns, values, device)

        # Comptage des épisodes terminés dans le rollout – on accumule proprement
        for r, d in zip(rewards, dones):
            episode_reward += r
            if d:
                episode_rewards.append(episode_reward)
                episode_reward = 0.0
                episode += 1
                if episode % 10 == 0:
                    mean20 = np.mean(episode_rewards[-20:])
                    print(f"Épisode {episode:4d}  |  Récompense moy. (20 derniers) : {mean20:.1f}")
                if episode >= N_EPISODES:
                    break

    env.close()

    # ────────────────────────────────────────────────────────
    # 7. Tracé des résultats
    # ────────────────────────────────────────────────────────
    window = 20
    smoothed = [
        np.mean(episode_rewards[max(0, i - window):i + 1])
        for i in range(len(episode_rewards))
    ]

    plt.figure(figsize=(10, 4))
    plt.plot(episode_rewards, alpha=0.4, label="Récompense par épisode")
    plt.plot(smoothed, linewidth=2, label=f"Moyenne glissante ({window} épisodes)")
    plt.xlabel("Épisode")
    plt.ylabel("Récompense totale")
    plt.title(f"A2C Convolutionnel – {ENV_NAME}")
    plt.legend()
    plt.tight_layout()
    plt.savefig("rewards.png", dpi=150)
    plt.show()
    print("Figure sauvegardée : rewards.png")


# ────────────────────────────────────────────────────────────
# Point d'entrée
# ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    train()
