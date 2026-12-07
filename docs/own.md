# The facts of a talk (kb/own.py)

A user says things no store holds: "Оля дала Ірі ключ. Іра поклала його в шухляду." The model keeps them for that
user alone and answers from them. This page is the contract of the part that KEEPS them. It knows no language: it
takes the same typed events as the store (kb/typed.py). Who turns the words of a user into events is another part
(the reader of the teacher's side), and it is not here yet.

## What is kept, and where

Every talk (a user of kb/session.py, Hub) has a store of its own. Nothing of it is written to the shared store, and
no other talk sees it. It lives in memory, is bounded, and leaves with the talk.

## A turn

A turn is a list of events. It is taken whole or not at all: if one event is refused, none is kept, and the answer
says which event was refused and why.

An event is an event of kb/typed.py (`typed.check` must pass). Its record is one of: `thing`, `names`, `referent`,
`claim`. Any other record is refused: concepts, witnesses, forms and the rest are said by the teacher, not in a talk.

- `thing`: its name begins with `own:` ("own:1", "own:key"). A thing of the talk. A name already taken by a live
  thing of the talk is refused.
- `names`, `referent`: of a live thing of the talk (`own:`). Of a thing of the shared store they are refused: a talk
  does not rename the world.
- `claim`: `thing` is a live thing of the talk. `value` is a typed value; `{"thing": T}` names a live thing of the
  talk (`own:`) or a thing of the shared store by its name there ("ukwiki:42"); a name that is neither is refused.
  `concept` is a concept the teacher declared (below), and the value must be of its kind (`typed.held` is not None);
  else refused. `witness`, `stage`, `key` are needed by the template and are not judged here.
- An `id` already taken in the talk: the same event again (the same `typed.digest`) changes nothing and is not an
  error (a retry); another event under a taken id is refused. Two events of one turn under one id: the same rule.
- `replace` and `withdraw` name a `target`: an event of this talk that is live (accepted, not replaced, not
  withdrawn). A replace carries a record of the same type as its target. Else refused.
- A thing is not withdrawn, and not replaced by a thing of another name, while a live event of the talk names it
  (a claim on it or with it as the value, its names, its referent). Withdraw those first.
- An event may lean on an earlier event of the same turn (a thing and a claim on it in one turn).
- The journal of a talk holds at most 2000 accepted events (the withdrawn and the replaced ones count: their ids
  stay taken). A turn that would pass it is refused whole, with the reason "full". Nothing is forgotten silently.

How one event is judged, in this order: it is an event of the template; its id is free (the same event again is
a retry and stops here); the journal has room (the count, and 262144 bytes of the events as JSON); the rules above.
The answer to a refused turn: `{"taken": false, "refused": the id of the event, "why": ...}`; for a turn over the
bound the id is "full". A withdraw is no saying: it is never live, so it is neither replaced nor withdrawn.

Said after the examiner's questions (teacher/own-stories-notes.md):
- A replace is judged against the talk without its target: a thing replaced under its own name is not "there
  already".
- A claim of a talk carries no `evidence`: it stands on what the user said, not on a passage of a text. Refused.
- A name that begins with `own:` is of the talk and is never looked for in the shared store.
- A concept declared twice by the teacher is an error of the teacher: the declarations are not taken.
- A state that does not hold (damaged, or of another shape) is refused by `restore` with an error, and the talk
  stays as it was.

## The order

Every accepted `assert` takes the next place in the order of the talk (1, 2, 3 ...), in the order of the list of
its turn. A `replace` takes the place of its target (so a correction of an early saying stays early: "ні, не в
шухляду, а в сумку" corrects where the key was put THEN; what was said after it still comes after). A `withdraw`
takes no place: its target is simply gone.

## Concepts

The teacher declares concepts with the record `concept` of kb/typed.py: a name, a `kind`, and two marks:
- `"many": true` - the concept holds several values at once ("має", "друг").
- `"changes": true` - the concept holds one value at a time and a later one takes the place of an earlier one
  ("місце"). New here; not allowed together with `many`.
- neither - one value, for ever ("дата народження", "ім'я").

## What holds

`holds(thing, concept)` looks at the live claims of the talk on that thing and concept, in their order. Two claims
say the same value when `typed.held(value, kind)` is equal (for `{"thing": T}`: the same name).

- **many**: a value holds when the last claim that says it has the sign 1. The answer lists the values that hold,
  in the order of the claims that support them.
- **changes**: walk the claims in order, with "the value now" empty at the start. A claim with the sign 1 makes its
  value the value now. A claim with the sign -1 on the value now empties it; on another value it changes nothing.
  At the end: a value -> it holds; empty -> nothing holds. An older value never comes back by itself.
- **one value for ever**: a value is said when the last claim that says it has the sign 1. One said value -> it
  holds. Several -> a conflict: all of them are given, none is chosen. None -> nothing holds.

The answer:

    {"status": "known" | "unknown" | "conflict", "values": [{"value": V, "by": ID}, ...]}

- `known`: for many - one or more values; for the others - exactly one.
- `unknown`: `values` is empty. Also for a thing or a concept the talk never spoke of.
- `conflict`: two or more values, in the order of their claims.
- `V` is the value as the supporting claim wrote it. `by` is the id of the claim that supports the value: the last
  live claim with the sign 1 that says it (for `changes`: the claim that made it the value now).

## Keeping a talk outside the model

`state()` gives the whole talk as plain data (JSON); `restore(state)` puts it back. After a restore every `holds`
answers exactly as before, ids stay taken, and the order goes on from where it was. `forget` drops the talk.
The state of the working state (the frames of kb/session.py) is kept together with it; a state of the old shape
(a plain list of frames) is still taken.
