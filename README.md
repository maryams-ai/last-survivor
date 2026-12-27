# The Last Survivor

A 3D third-person zombie survival game in Python, where classic AI algorithms run the zombies, the survival advisor and an autopilot that can play the whole game by itself.

Built as a final project for CSC262 Artificial Intelligence Lab. The real problem behind it is disaster survival planning: where to go, which route is safest, and which scarce supplies to fetch first while the danger keeps moving.

![Main menu](images/menu.jpg)

## Play online

**[Play in your browser](https://maryams-ai.github.io/last-survivor/)**, nothing to install. A computer with a keyboard and mouse works best; phones get touch controls. The first load can take 30 seconds or more.

## Run it

You need Python 3 and a graphics card with OpenGL support. Developed and tested on Windows 11 with Python 3.14.

```
git clone https://github.com/maryams-ai/last-survivor.git
cd last-survivor
pip install panda3d numpy
python last_survivor.py
```

Press **Enter** to play, or **P** to watch the AI play. The first start takes longer because the game generates its own music and sound effects.

## Goal

Survive five missions and escape by helicopter.

| Mission | What to do |
|---|---|
| 1. The Awakening | Find the axe and the flashlight in the house |
| 2. Find Supplies | Get 3 food, 3 water and 1 medicine, then store them at the shelter |
| 3. The Hospital | Get 2 antivirals and the bunker keycard, then return to the shelter |
| 4. The Secret | Read 3 secret files in the forest bunker |
| 5. The Escape | Collect 3 fuel cans, refuel the helicopter, survive 30 seconds and board |

![Two infected in the hospital](images/combat.jpg)

## Controls

The game also shows these on screen, with a hint for what to press next.

| Key | Action |
|---|---|
| W A S D | Move |
| Arrow keys | Up / Down to walk, Left / Right to turn |
| Mouse | Look around |
| Left click | Hit or shoot |
| E | Pick up, use, store, sleep |
| Shift / Ctrl / Space | Run / walk quietly / jump |
| 1, 2, 3 | Axe, pistol, shotgun |
| H, G, J | Use medicine, food, water |
| Q | Throw a bottle to distract zombies |
| F | Flashlight |
| M | City map |
| T | Plan a supply run with the Genetic Algorithm |
| Tab | AI View: see what the AI is thinking |
| P | Autopilot on / off |
| F1 | Show / hide the controls list |
| Esc | Pause (then R for a new city, X to quit) |

## The AI inside

| Technique | What it does in the game |
|---|---|
| A* search with a danger map | Finds routes that avoid known zombies |
| Breadth-first search | Spreads sound through the city, so zombies hear noise |
| Prolog-style expert system | Decides zombie behaviour and gives survival advice with reasons |
| Constraint satisfaction (MRV, forward checking) | Places key items so every mission can be completed |
| Genetic Algorithm | Orders the stops of a supply run |

Press **Tab** while playing to see the current route, the rules that fired and the planner's results.

![AI View](images/ai_view.jpg)

![City map with the planned supply run](images/map.jpg)

## Results

Measured with `python last_survivor.py --bench`:

- A* expanded 77% fewer nodes than uniform-cost search (426 against 1,886) and found paths of the same cost.
- Over 12 generated cities, the autopilot escaped 11 times with danger-aware A* and 8 times with plain shortest paths, taking 40% less damage on average. Twelve cities is a small sample, so treat this as an indication.
- The Genetic Algorithm found the best order every time for 8 stops. For 14 stops, hill climbing with 10 restarts did slightly better (98.5% against 96.3% average quality).

The full method, complexity analysis and limitations are in [the report](last_survivor_report.docx).

## Tests

```
python last_survivor.py --test     # 22 correctness checks
python last_survivor.py --bench    # experiments, about 90 seconds
```

## Files

- `last_survivor.py`: the whole game, including graphics, audio and AI
- `last_survivor_report.docx`: project report

## Credits

Built with [Panda3D](https://www.panda3d.org/) and [NumPy](https://numpy.org/). Developed with the help of an AI assistant (Claude), as acknowledged in the report.
