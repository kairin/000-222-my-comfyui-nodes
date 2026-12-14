# Contract: Planner plan

The planner is the owner's llama.cpp chat node. It sees the photo at about one megapixel and the owner's lists. It returns one JSON object. The graph reads five keys from it.

## Request

- **Instructions**: `prompts/planner_off.txt` when `fill_clutter` is off, `prompts/planner_on.txt` when it is on.
- **Prompt text**, built by the graph:

```text
REMOVE:
<remove_list>

REPLACE:
<replace_list>

ANATOMY: <on or off>
ANATOMY NOTE: <anatomy_note>
ANATOMY REFERENCE SHOWS: <description from prompts/describe.txt, when on>
```

- **Settings**: temperature 0.1, token limit 1500, no continuation. These are the v1 values.

## Answer

```json
{
  "lama_targets": "pool ladder, white towel",
  "edit_targets": "sunglasses, swimming pool, people in the background:4",
  "anatomy_target": "",
  "edit_caption": "Remove the sunglasses and show the man's open eyes. Replace the swimming pool with a koi pond with orange and white koi. ...",
  "notes": "Not seen: beach ball."
}
```

| Key | Rule |
|---|---|
| all five | Present. The value is a string. Use `""` for none. No lists and no nested objects. |
| `lama_targets` | Always `""` in the off prompt. In the on prompt: only objects that no person or animal wears, holds or touches. |
| `edit_targets` | Every other item from both lists. With the off prompt: every item from both lists. |
| `anatomy_target` | One phrase for the body area in the photo where the anatomy goes. `""` when ANATOMY is off. |
| target phrases | Separated by commas. Each phrase has 1 to 6 words and names the thing as it looks in the photo. No `left`, `right`, `top`, `bottom`, `upper`, `lower`, `front`, `back`, `near`, `behind`. No parentheses. |
| several instances | An item with more than one visible instance is written `phrase:N`, with N from 2 to 8, whether the owner's line is singular or plural. If the owner's line narrows the item (for example "the man's sunglasses"), the phrase describes only that instance. |
| `edit_caption` | Names each replacement with specific nouns. Says what shows behind each removed item. Uses the terms of the anatomy description when ANATOMY is on. Keeps everything else unchanged. |
| `notes` | Lists each item from the lists that is not in the photo. States any mismatch between the reference and the photo. `""` if none. |

## Prompt files must contain

1. The five keys and the string rule.
2. The phrase rules and the position-word list.
3. The several-instances rule with one `phrase:N` example in which the owner's line is singular.
4. One worked example in which a worn item (sunglasses) is in `edit_targets`.
5. The worked example from v1 that fixed the wrong-hand runs (a free-standing object and a body part).
6. In the on prompt only: the rule for `lama_targets` and one example with a free-standing object there.
7. An instruction to return the JSON object and nothing else.

`describe.txt` asks for a plain description of the body part in the reference: what it is, its shape, size relative to the body, pose and skin tone, in 40 to 80 words, with no judgement.

## What the graph does with the answer

- It reads each key with the built-in JSON extract node. [Source] That node finds the first `{` that decodes as JSON. Text before or after the object and code fences are accepted. An invalid or cut-off object gives `""` for every key.
- It does not trust `lama_targets` when `fill_clutter` is off. It joins that text into the edit targets and uses an empty fill string.
- A plan is **usable** when at least one target key has content.
- With the fast fill on, it removes detected people and animals from the fill area. This guard does not read the plan.

## Check (planner check, SC-003)

For each of 20 answers:

| # | Check | Pass for the set |
|---|---|---|
| 1 | One JSON object with the five keys, each a string | at least 19 of 20 |
| 2 | With the off prompt, `lama_targets` is `""` | 20 of 20 |
| 3 | No position word in any target phrase | 20 of 20 |
| 4 | The item with several instances has `:N` | at least 4 of 5 calls with the list that has that item |
| 5 | Every replacement from `replace_list` is named in `edit_caption` | 20 of 20 |

If check 1 gives fewer than 19, a constraint in the chat node becomes a separate feature (research D13).
