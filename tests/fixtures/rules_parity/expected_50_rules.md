# 动态规则与墓碑 (Session Rules & Tombstones)
| ID | 版本 | 作用域 (Scope) | 生效规则内容 (Active Rule) |
|---|---|---|---|
| 📌 R21 | v3 | global | pinned rule first |
| 📌 R22 | v1 | trpg#1 | pinned rule second |
| R1 | v2 | global | alpha ｜ pipe second line |
| R2 | v1 | trpg#1 | instance scoped rule |
| R3 | v1 | trpg | game scoped rule |
| R4 | v1 | global | active rule number 4 |
| R5 | v1 | global | active rule number 5 |
| R6 | v1 | global | active rule number 6 |
| R7 | v1 | global | active rule number 7 |
| R8 | v1 | global | active rule number 8 |
| R9 | v1 | global | active rule number 9 |
| R10 | v1 | global | active rule number 10 |
| R11 | v1 | global | active rule number 11 |
| R12 | v1 | global | active rule number 12 |
| R13 | v1 | global | active rule number 13 |
| R14 | v1 | global | active rule number 14 |
| R15 | v1 | global | active rule number 15 |
| R16 | v1 | global | active rule number 16 |
| R17 | v1 | global | active rule number 17 |
| R18 | v1 | global | active rule number 18 |
- ℹ️ 另有 2 条生效规则未完整展开；调用 manage_rules(action="list") 查看全部。
## 🚫 已废弃规则（严禁复活或模仿）
| 墓碑ID | 作用域 | 已废弃规则（禁止执行/禁止重新添加） | 废弃原因 |
|---|---|---|---|
| R103 | global | retired rule 3 ｜ old line | reason 3 |
| R104 | trpg | retired rule 4 | 用户废除 |
| R105 | global | retired rule 5 | reason 5 ｜ pipe |
| R106 | trpg | retired rule 6 | reason 6 |
| R107 | global | retired rule 7 | reason 7 |
| R108 | trpg | retired rule 8 | reason 8 |
| R109 | global | retired rule 9 | reason 9 |
| R110 | trpg | retired rule 10 | reason 10 |
| R111 | global | retired rule 11 | reason 11 |
| R112 | trpg | retired rule 12 | reason 12 |
- 💡 当用户在本会话提出持续生效的规则、偏好、格式约束或禁令时，须当回合调用 `manage_rules(action="add", text="...")`（默认 `scope="global"`；仅在激活模式/游戏时可传上下文中显示的活跃实例或模式 `scope`）落档并持续遵守；修改用 `manage_rules(action="update", rule_id="R#", text="...")`、置顶用 `manage_rules(action="pin", rule_id="R#")`、废除用 `manage_rules(action="retire", rule_id="R#", reason="...")`，严禁只口头答应或让用户复述。表内编号（R#）仅供工具索引，须自然落实规则，严禁在正文中写出“根据规则R#”等出戏措辞（用户主动查改规则时除外）。
