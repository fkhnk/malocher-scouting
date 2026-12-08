# Kalibrierung des Malocher-Index

Stichprobe: 239 Feldspieler (StatsBomb Open Data, >= 270 Min.)

| Attribut | v1 (theoretisch) | NNLS-kalibriert | Shrinkage 50 % | v2 (gerundet, verwendet) |
| --- | --- | --- | --- | --- |
| power_stamina | 0.30 | 0.64 | 0.471 | 0.45 |
| mentality_aggression | 0.20 | 0.00 | 0.100 | 0.10 |
| defending_standing_tackle | 0.20 | 0.00 | 0.100 | 0.10 |
| mentality_interceptions | 0.15 | 0.36 | 0.254 | 0.25 |
| power_strength | 0.15 | 0.00 | 0.075 | 0.10 |

| Variante | rho Kreuzvalidierung (Mittel) | SD |
| --- | --- | --- |
| v1 (theoretisch) | 0.190 | 0.140 |
| kalibriert (NNLS) | 0.278 | 0.133 |
| Shrinkage 50 % | 0.243 | 0.136 |

Gesamte Stichprobe (in-sample): v1 rho = 0.196 (p = 0.0024), v2 rho = 0.247 (p = 0.00011)

| Positionsgruppe | n | rho v1 | rho v2 |
| --- | --- | --- | --- |
| Abwehr | 115 | 0.10 | 0.21 |
| Angriff | 51 | -0.02 | 0.05 |
| Mittelfeld | 73 | 0.28 | 0.24 |
