import gmsh

gmsh.initialize()
gmsh.model.add("tension_bar")

L, W, H = 1.0, 0.1, 0.1
lc = 0.01

gmsh.model.occ.addBox(0, 0, 0, L, W, H)
gmsh.model.occ.synchronize()

# --- サイズ制御を追加 ---
gmsh.option.setNumber("Mesh.CharacteristicLengthMin", lc)
gmsh.option.setNumber("Mesh.CharacteristicLengthMax", lc)

# --- 物理グループ設定 ---
left = gmsh.model.occ.getEntitiesInBoundingBox(0, 0, 0, 0, W, H, 2)
gmsh.model.addPhysicalGroup(2, [s[1] for s in left], tag=1)
gmsh.model.setPhysicalName(2, 1, "fixed")

right = gmsh.model.occ.getEntitiesInBoundingBox(L, 0, 0, L, W, H, 2)
gmsh.model.addPhysicalGroup(2, [s[1] for s in right], tag=2)
gmsh.model.setPhysicalName(2, 2, "load")

vol = gmsh.model.occ.getEntities(dim=3)
gmsh.model.addPhysicalGroup(3, [vol[0][1]], tag=10)
gmsh.model.setPhysicalName(3, 10, "bar")

gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
gmsh.model.mesh.generate(3)
gmsh.write("tension_bar.msh")

gmsh.finalize()
print("✅ Saved: tension_bar.msh (Gmsh 2.2 format)")
