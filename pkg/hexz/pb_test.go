package hexz

import (
	"testing"

	pb "github.com/dnswlt/hexz/pkg/hexzpb"
)

func TestCellTypeEnumsAligned(t *testing.T) {
	wantLen := int(cellTypeLen)
	if gotLen := len(pb.Field_CellType_name); wantLen != gotLen {
		t.Errorf("CellType enums are not aligned: want %d, got %d", wantLen, gotLen)
	}
	expectedPairs := []struct {
		p pb.Field_CellType
		e CellType
	}{
		{pb.Field_NORMAL, CellNormal},
		{pb.Field_DEAD, CellDead},
		{pb.Field_GRASS, CellGrass},
		{pb.Field_ROCK, CellRock},
		{pb.Field_FIRE, CellFire},
		{pb.Field_FLAG, CellFlag},
		{pb.Field_PEST, CellPest},
		{pb.Field_DEATH, CellDeath},
	}
	if len(expectedPairs) != int(cellTypeLen) {
		t.Errorf("Please update expectedPairs with added enums")
	}
	for _, p := range expectedPairs {
		if int(p.p) != int(p.e) {
			t.Errorf("CellType enum mismatch for %s", p.p.String())
		}
	}
}
